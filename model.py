# pyright: reportPrivateImportUsage=false
import itertools
import math
from typing import Any, Literal, final

import lightning
import torch
import torchmetrics
from pytorch_metric_learning.utils.accuracy_calculator import AccuracyCalculator
from pytorch_metric_learning.losses import TripletMarginLoss
from pytorch_metric_learning.miners import BatchHardMiner, TripletMarginMiner
from torch import nn


# copied from: https://pytorch-tutorials-preview.netlify.app/beginner/transformer_tutorial.html
@final
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 1000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    # @torch.compile(options={"triton.cudagraphs": False})
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1), :]  # pyright: ignore[reportIndexIssue]
        return self.dropout(x)


@final
class L2LayerNorm(nn.Module):
    def __init__(self):
        super().__init__()

    # @torch.compile(options={"triton.cudagraphs": False})
    def forward(self, data: torch.Tensor) -> torch.Tensor:
        return nn.functional.normalize(data, 2, 1, 1e-12)


@final
class Model(lightning.LightningModule):
    def __init__(
        self,
        num_features: int,
        embed_dim: int,
        num_attn_heads: int,
        ff_dim: int,
        num_transformer_blocks: int,
        num_mlp_units: int,
        lr: float,
        dropout: float,
        pooling: Literal["cls", "mean", "max", "min"],
        optimiser: Literal["adam", "adamw", "sgd"],
        triplet_margin: float,
        weight_decay: float,
        warmup_steps: int,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.accuracy_calculator = AccuracyCalculator(k="max_bin_count")
        self.lr = lr
        self.warmup_steps = warmup_steps
        self.optimiser: Literal["adam", "adamw", "sgd"] = optimiser
        self.weight_decay = weight_decay
        self.pooling: Literal["cls", "mean", "max", "min"] = pooling
        self.in_proj = nn.Linear(num_features, embed_dim)
        self.in_norm = nn.LayerNorm(embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.out_norm = L2LayerNorm()
        self.positional_encoding = PositionalEncoding(embed_dim, dropout)
        self.loss = TripletMarginLoss(margin=triplet_margin)
        self.triplet_miner = TripletMarginMiner(type_of_triplets="semihard")

        if pooling == "cls":
            self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
            nn.init.normal_(self.cls_token, std=0.02)

        self.transformer_blocks = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                embed_dim,
                num_attn_heads,
                ff_dim,
                dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            ),
            num_transformer_blocks,
        )
        self.transformer_blocks = self.transformer_blocks
        self.mlp_units = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            *list(
                itertools.chain(
                    *[
                        (
                            nn.Linear(embed_dim, embed_dim),
                            nn.GELU(),
                            nn.Dropout(dropout),
                        )
                        for _ in range(num_mlp_units)
                    ]
                )
            ),
        )
        self.mlp_units = self.mlp_units
        self.val_step_outputs = []

    # @torch.compile(options={"triton.cudagraphs": False})
    def pooling_layer(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        match self.pooling:
            case "cls":
                return x[:, 0]
            case "mean":
                return x.mean(dim=1)
            case "max":
                return x.max(dim=1).values
            case "min":
                return x.min(dim=1).values

    # @torch.compile(options={"triton.cudagraphs": False})
    def forward(self, data: torch.Tensor) -> torch.Tensor:
        x = self.in_proj(data)
        x = self.in_norm(x)
        if self.pooling == "cls":
            cls = self.cls_token.expand(x.size(0), -1, -1)
            x = torch.cat([cls, x], dim=1)
        x = self.positional_encoding(x)
        x = self.transformer_blocks(x)
        x = self.pooling_layer(x)
        x = self.mlp_units(x)
        x = self.out_proj(x)
        return self.out_norm(x)

    def shared_step(
        self, batch: tuple[torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        data, labels = batch
        embeddings = self.forward(data)
        triplets = self.triplet_miner(embeddings, labels)
        self.log("num_triplets", len(triplets[0]), on_step=False, on_epoch=True)
        self.log("embedding_dim_stddev_mean", embeddings.std(dim=0).mean(), on_step=False, on_epoch=True)
        loss = self.loss(embeddings, labels, triplets)
        return loss, embeddings, labels

    def training_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        loss, _, labels = self.shared_step(batch)
        self.log(
            "train_loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            batch_size=int(labels.size(0)),
        )
        return loss

    def validation_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        loss, embeddings, labels = self.shared_step(batch)
        self.val_step_outputs.append((embeddings.detach().cpu(), labels.detach().cpu()))
        self.log(
            "val_loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=int(labels.size(0)),
        )
        return loss

    def on_validation_epoch_end(self) -> None:
        embeddings = torch.cat([x[0] for x in self.val_step_outputs])
        labels = torch.cat([x[1] for x in self.val_step_outputs])

        indices = torch.randperm(embeddings.size(0))[:4096]
        embeddings = embeddings[indices]
        labels = labels[indices]

        metrics = self.accuracy_calculator.get_accuracy(
            query=embeddings,
            reference=embeddings,
            query_labels=labels,
            reference_labels=labels,
            ref_includes_query=True
        )
        self.val_step_outputs.clear()
        for metric_name, value in metrics.items():
            self.log(f"val_{metric_name}", value, prog_bar=False)

    def configure_optimizers(self):
        match self.optimiser:
            case "adamw":
                optimiser = torch.optim.AdamW(
                    self.parameters(),
                    lr=self.lr,
                    weight_decay=self.weight_decay,
                    fused=True,
                )
            case "adam":
                optimiser = torch.optim.Adam(
                    self.parameters(),
                    lr=self.lr,
                    weight_decay=self.weight_decay,
                    fused=True,
                )
            case "sgd":
                optimiser = torch.optim.SGD(
                    self.parameters(),
                    lr=self.lr,
                    weight_decay=self.weight_decay,
                    fused=True,
                )

        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimiser, start_factor=1e-3, total_iters=self.warmup_steps
        )
        
        total_steps = int(self.trainer.estimated_stepping_batches)
        
        cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimiser, T_max=max(total_steps - self.warmup_steps, 1)
        )
        
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimiser,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[self.warmup_steps],
        )

        return {
            "optimizer": optimiser,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }


