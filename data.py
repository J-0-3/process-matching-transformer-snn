import glob

import lightning
from sklearn.model_selection import KFold
import torch
from pytorch_metric_learning.samplers import MPerClassSampler
import pandas as pd
import numpy as np


DROP_COLS = [
    "vm_id",
    "exp_no",
    "sample_no",
    "pid",
    "ppid",
    "label",
    "sample_time",
    "process_creation_time",
    "cpu_num",
    "gid_real",
    "gid_saved",
    "gid_effective",
]


ZERO_COLS = ["mem_swap", "mem_lib", "mem_dirty", "ionice_ioclass"]

GROUP_KEYS = ["exp_no", "pid", "name", "process_creation_time"]

MIN_SEQ_LEN = 10
NUM_WORKERS = 12


class WindowedDataset(torch.utils.data.Dataset):
    def __init__(self, data: list[tuple[int, torch.Tensor]], window_size: int):
        self.window_size = window_size

        self.features = torch.cat([seq for _, seq in data], dim=0)

        index = []
        labels = []
        current_offset = 0

        for label, seq in data:
            seq_len = len(seq)
            for start in range(0, seq_len - window_size + 1, window_size):
                index.append(current_offset + start)
                labels.append(label)
            current_offset += seq_len

        self.index = torch.tensor(index, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        start_row = self.index[idx]
        return self.features[start_row : start_row + self.window_size], self.labels[idx]


def _preprocess_onehot_status(data):
    return pd.concat(
        [data, pd.get_dummies(data["status"], prefix="status")], axis=1
    ).drop(columns=["status"])


def _preprocess_drop_kthreads(data):
    return data[(data["pid"] != 2) & (data["ppid"] != 2)]


def _preprocess_add_relative_time(data):
    sample_time = pd.to_datetime(data["sample_time"])
    creation_time = pd.to_datetime(data["process_creation_time"])
    return data.assign(
        rel_timestamp=((sample_time - creation_time).dt.total_seconds()).astype(int)
    )


def _preprocess_translate_nice(data):
    return data.assign(nice=data["nice"] + 20)


def _preprocess_drop_cols(data):
    cols_to_drop = [c for c in DROP_COLS + ZERO_COLS if c not in GROUP_KEYS]
    return data.drop(columns=cols_to_drop)

def _preprocess_clip_neg(data):
    cols_to_clip = [c for c in data.columns if c not in GROUP_KEYS and not c.startswith("status") and c != "rel_timestamp"]
    data[cols_to_clip] = data[cols_to_clip].clip(lower=0)
    return data

def _preprocess_log_normalise(data):
    cols_to_normalise = [c for c in data.columns if c not in GROUP_KEYS and not c.startswith("status") and c != "rel_timestamp"]
    data[cols_to_normalise] = np.log1p(data[cols_to_normalise])
    return data

def _calc_labels_numeric(data: pd.DataFrame) -> dict[str, int]:
    labels = sorted(data["name"].unique())
    return {label: labels.index(label) for label in labels}


def _preprocess_common(data):
    data = _preprocess_onehot_status(data)
    data = _preprocess_drop_kthreads(data)
    data = _preprocess_add_relative_time(data)
    data = _preprocess_translate_nice(data)
    data = _preprocess_drop_cols(data)
    data = _preprocess_clip_neg(data)
    data = _preprocess_log_normalise(data)
    return data


def _preprocess_split_sequences(data, labels_numeric):
    feature_cols = [c for c in data.columns if c not in GROUP_KEYS]
    return [
        (
            labels_numeric[group["name"].iloc[0]],
            torch.from_numpy(group[feature_cols].to_numpy(dtype=np.float32)),
        )
        for _, group in data.groupby(GROUP_KEYS, sort=False)
        if len(group) >= MIN_SEQ_LEN
    ]


def _calc_standardisation_params(data):
    cols = [
        c
        for c in data.columns
        if c not in GROUP_KEYS and not c.startswith("status") and c != "rel_timestamp"
    ]
    mean = data[cols].mean()
    stddev = data[cols].std()
    stddev[stddev == 0] = 1e-6
    return mean, stddev


def _preprocess_standardise(data, mean, stddev):
    data = data.copy()
    data[mean.index] = (data[mean.index] - mean) / stddev
    return data


def load_and_preprocess_kfolds(path: str, k: int):
    csv_files = sorted(glob.glob(f"{path}/*.csv"))
    data = pd.concat(pd.read_csv(f) for f in csv_files)
    exp_nos = np.array(sorted(data["exp_no"].unique()))
    kfold = KFold(k, shuffle=True, random_state=0)
    labels_numeric = _calc_labels_numeric(data)
    for i, (train_idx, val_idx) in enumerate(kfold.split(exp_nos)):
        train_exps = set(exp_nos[train_idx])
        val_exps = set(exp_nos[val_idx])
        print(f"Preprocessing training data for fold {i}/{k}")
        train_data = _preprocess_common(data[data["exp_no"].isin(train_exps)])
        print("Preprocessing validation data")
        val_data = _preprocess_common(data[data["exp_no"].isin(val_exps)])
        mean, stddev = _calc_standardisation_params(train_data)
        print(f"Standardising training data for fold {i}/{k}")
        train_data = _preprocess_standardise(train_data, mean, stddev)
        print(f"Standardising validation data for fold {i}/{k}")
        val_data = _preprocess_standardise(val_data, mean, stddev)
        print(f"Splitting fold {i}/{k} into sequences")
        train_data = _preprocess_split_sequences(train_data, labels_numeric)
        val_data = _preprocess_split_sequences(val_data, labels_numeric)
        yield train_data, val_data  # lazy for performance


def load_and_preprocess_tv_split(path: str, train_split: float):
    csv_files = sorted(glob.glob(f"{path}/*.csv"))
    data = pd.concat(pd.read_csv(f) for f in csv_files)
    exp_nos = sorted(data["exp_no"].unique())
    train_exps = set(exp_nos[: int(train_split * len(exp_nos))])
    val_exps = set(exp_nos[int(train_split * len(exp_nos)) :])
    labels_numeric = _calc_labels_numeric(data)
    print("Preprocessing training data")
    train_data = _preprocess_common(data[data["exp_no"].isin(train_exps)])
    print("Preprocessing validation data")
    val_data = _preprocess_common(data[data["exp_no"].isin(val_exps)])
    mean, stddev = _calc_standardisation_params(train_data)
    print("Standardising training data")
    train_data = _preprocess_standardise(train_data, mean, stddev)
    print("Standardising validation data")
    val_data = _preprocess_standardise(val_data, mean, stddev)
    print("Splitting into sequences")
    train_data = _preprocess_split_sequences(train_data, labels_numeric)
    val_data = _preprocess_split_sequences(val_data, labels_numeric)
    return train_data, val_data


class DataModule(lightning.LightningDataModule):
    def __init__(
        self,
        train_data: list[tuple[int, torch.Tensor]],
        val_data: list[tuple[int, torch.Tensor]],
        batch_size: int,
        class_samples_per_batch: int,
        window_size: int,
    ):
        super().__init__()
        self.batch_size = batch_size
        self.class_samples_per_batch = class_samples_per_batch
        self.window_size = window_size
        self.train_data = train_data
        self.val_data = val_data
        self.train_dataset = None
        self.val_dataset = None

    def setup(self, stage):
        self.train_dataset = WindowedDataset(self.train_data, self.window_size)
        self.val_dataset = WindowedDataset(self.val_data, self.window_size)

    def train_dataloader(self) -> torch.utils.data.DataLoader:
        assert self.train_dataset is not None
        sampler = MPerClassSampler(
            self.train_dataset.labels, m=self.class_samples_per_batch
        )
        return torch.utils.data.DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            sampler=sampler,
            pin_memory=True,
            num_workers=NUM_WORKERS,
            prefetch_factor=2,
            persistent_workers=True,
            drop_last=True,
        )

    def val_dataloader(self) -> torch.utils.data.DataLoader:
        assert self.val_dataset is not None
        sampler = MPerClassSampler(
            self.val_dataset.labels, m=self.class_samples_per_batch
        )
        return torch.utils.data.DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            sampler=sampler,
            pin_memory=True,
            num_workers=NUM_WORKERS,
            prefetch_factor=2,
            persistent_workers=True,
            drop_last=True,
        )
