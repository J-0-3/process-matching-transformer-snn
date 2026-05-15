import argparse
from functools import partial
import gc
import pickle
from typing import Any

import lightning
import torch
import wandb
from lightning.pytorch.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from lightning.pytorch.loggers import WandbLogger

from data import DataModule, load_and_preprocess_tv_split
from model import Model
from utils import DimensionalCollapseCallback

torch.set_float32_matmul_precision("medium")

NUM_FEATURES = 30

SWEEP_CONFIG: dict[str, Any] = {
    "name": "hyperparameter-sweep",
    "method": "bayes",
    "metric": {"name": "val_NMI", "goal": "maximize"},
    "parameters": {
        "window_size": {"values": [4, 8, 16]},
        "batch_size": {"values": [256, 512, 1024]},
        "class_samples_per_batch": {"values": [4, 8, 16]},
        "embed_dim": {"values": [64, 128, 256]},
        "num_attn_heads": {"values": [1, 2, 4, 8]},
        "ff_multiplier": {"values": [1, 2, 4, 8]},
        "num_transformer_blocks": {"values": [1, 2, 3, 4, 5, 6]},
        "num_mlp_units": {"values": [0, 1, 2, 3, 4]},
        "pooling": {"values": ["cls", "mean", "max", "min"]},
        "dropout": {"min": 0.05, "max": 0.3},
        "lr": {"min": 0.0001, "max": 0.001},
        "weight_decay": {"min": 1e-6, "max": 1e-3},
        "triplet_margin": {"values": [0.1, 0.2, 0.5]},
        "optimiser": {"values": ["adam", "adamw"]},
    },
}


def train(train_data, val_data) -> None:
    with wandb.init() as run:
        config = run.config
        window_size = config.window_size
        if config.pooling == "cls":
            window_size -= 1  # make room for CLS token

        wandb.define_metric("val_loss", summary="min")
        wandb.define_metric("train_loss_epoch", summary="min")

        datamodule = DataModule(
            batch_size=config.batch_size,
            class_samples_per_batch=config.class_samples_per_batch,
            window_size=window_size,
            train_data=train_data,
            val_data=val_data,
        )

        model = Model(
            num_features=NUM_FEATURES,
            embed_dim=config.embed_dim,
            num_attn_heads=config.num_attn_heads,
            ff_dim=config.embed_dim * config.ff_multiplier,
            num_transformer_blocks=config.num_transformer_blocks,
            num_mlp_units=config.num_mlp_units,
            lr=config.lr,
            dropout=config.dropout,
            pooling=config.pooling,
            triplet_margin=config.triplet_margin,
            weight_decay=config.weight_decay,
            optimiser=config.optimiser,
            warmup_steps=200,
        )

        logger = WandbLogger(
            experiment=run,
            log_model=True,
        )

        trainer = lightning.Trainer(
            max_epochs=100,
            accelerator="auto",
            log_every_n_steps=1,
            precision="bf16-mixed",
            logger=logger,
            enable_progress_bar=False,
            num_sanity_val_steps=0,
            callbacks=[
                ModelCheckpoint(
                    monitor="val_NMI",
                    mode="max",
                    save_top_k=1,
                    filename="model-best-{epoch}-{val_NMI:.4f}",
                ),
                EarlyStopping(
                    monitor="val_NMI",
                    mode="max",
                    patience=10,
                ),
                LearningRateMonitor(logging_interval="step"),
                DimensionalCollapseCallback(
                    0.0001, 2
                ),
            ],
        )

        trainer.fit(model, datamodule=datamodule)
        del trainer, model, datamodule
        gc.collect()
        torch.cuda.empty_cache()
        # torch._dynamo.reset() # fix OOM?? (https://github.com/pytorch/pytorch/issues/93583)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--trials",
        type=int,
        default=50,
    )
    parser.add_argument("--project", type=str, help="Weight and Biases project name")
    parser.add_argument(
        "--preprocessed",
        type=bool,
    )
    args = parser.parse_args()

    sweep_id = wandb.sweep(SWEEP_CONFIG, project=args.project)
    if args.preprocessed:
        with open("train.pkl", "rb") as f:
            train_data = pickle.load(f)
        with open("val.pkl", "rb") as f:
            val_data = pickle.load(f)
    else:
        train_data, val_data = load_and_preprocess_tv_split("./malware_csv", 0.6)
    if not args.preprocessed:
        with open("train.pkl", "wb") as f:
            pickle.dump(train_data, f)
        with open("val.pkl", "wb") as f:
            pickle.dump(val_data, f)
    wandb.agent(
        sweep_id,
        partial(train, train_data, val_data),
        count=args.trials,
        project=args.project,
    )


if __name__ == "__main__":
    main()
