import argparse
import gc

import lightning
import pandas as pd
import torch
import wandb
from lightning.pytorch.callbacks import (
    LearningRateMonitor,
    ModelCheckpoint,
)
from lightning.pytorch.loggers import WandbLogger

from data import DataModule, load_and_preprocess_kfolds
from model import Model

torch.set_float32_matmul_precision("medium")

NUM_FEATURES = 30


def train_fold(
    config: pd.Series, train_data, val_data, project: str, name: str, group: str
) -> None:
    with wandb.init(
        project=project, name=name, group=group, config=config.to_dict(), tags=["kfold"]
    ) as run:
        window_size = int(config["window_size"])
        if config["pooling"] == "cls":
            window_size -= 1

        datamodule = DataModule(
            batch_size=int(config["batch_size"]),
            class_samples_per_batch=int(config["class_samples_per_batch"]),
            window_size=window_size,
            train_data=train_data,
            val_data=val_data,
        )

        model = Model(
            num_features=NUM_FEATURES,
            embed_dim=int(config["embed_dim"]),
            num_attn_heads=int(config["num_attn_heads"]),
            ff_dim=int(config["embed_dim"]) * int(config["ff_multiplier"]),
            num_transformer_blocks=int(config["num_transformer_blocks"]),
            num_mlp_units=int(config["num_mlp_units"]),
            lr=float(config["lr"]),
            dropout=float(config["dropout"]),
            pooling=config["pooling"],
            triplet_margin=float(config["triplet_margin"]),
            weight_decay=float(config["weight_decay"]),
            optimiser=config["optimiser"],
            warmup_steps=200,
        )

        trainer = lightning.Trainer(
            max_epochs=50,
            accelerator="auto",
            precision="bf16-mixed",
            logger=WandbLogger(experiment=run, log_model=True),
            enable_progress_bar=False,
            num_sanity_val_steps=0,
            callbacks=[
                ModelCheckpoint(monitor="val_NMI", mode="max", save_top_k=1),
                LearningRateMonitor(logging_interval="step"),
            ],
        )

        trainer.fit(model, datamodule=datamodule)
        del trainer, model, datamodule
        gc.collect()
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hyperparameters", type=str)
    parser.add_argument("--project", type=str)
    parser.add_argument("--folds", type=int)
    parser.add_argument("--top-n", type=int)
    args = parser.parse_args()

    configs = pd.read_csv(args.hyperparameters)[:args.top_n]

    for i, (train_data, val_data) in enumerate(
        load_and_preprocess_kfolds("./malware_csv", args.folds)
    ):
        for j, hyperparams in configs.iterrows():
            print(f"Training with hyperparameter set {j} on fold {i}/{args.folds}")
            train_fold(
                hyperparams,
                train_data,
                val_data,
                args.project,
                f"config-{j}-fold-{i}",
                f"config-{j}",
            )


if __name__ == "__main__":
    main()
