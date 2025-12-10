"""PyTorch Dataset classes for toxic content classification."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from transformers import AutoTokenizer, PreTrainedTokenizer

from src.utils.logging import get_logger

logger = get_logger(__name__)


class ToxicDataset(Dataset):
    """PyTorch Dataset for toxic content classification."""

    def __init__(
        self,
        texts: list[str],
        labels: np.ndarray | None = None,
        tokenizer: PreTrainedTokenizer | None = None,
        max_length: int = 256,
        model_name: str = "distilbert-base-uncased",
    ):
        """Initialize dataset.

        Args:
            texts: List of text samples
            labels: Array of labels (num_samples, num_labels)
            tokenizer: Pre-trained tokenizer
            max_length: Maximum sequence length
            model_name: Model name for tokenizer
        """
        self.texts = texts
        self.labels = labels
        self.max_length = max_length

        # Initialize tokenizer
        if tokenizer is None:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        else:
            self.tokenizer = tokenizer

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        text = str(self.texts[idx])

        # Tokenize
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        item = {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
        }

        # Add labels if available
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.float32)

        return item


class StreamingToxicDataset(Dataset):
    """Memory-efficient dataset that loads data on-the-fly."""

    def __init__(
        self,
        file_path: str | Path,
        text_column: str = "comment_text",
        label_columns: list[str] | None = None,
        tokenizer: PreTrainedTokenizer | None = None,
        max_length: int = 256,
        model_name: str = "distilbert-base-uncased",
        chunksize: int = 10000,
    ):
        """Initialize streaming dataset.

        Args:
            file_path: Path to parquet/csv file
            text_column: Name of text column
            label_columns: List of label column names
            tokenizer: Pre-trained tokenizer
            max_length: Maximum sequence length
            model_name: Model name for tokenizer
            chunksize: Chunk size for reading
        """
        self.file_path = Path(file_path)
        self.text_column = text_column
        self.label_columns = label_columns or [
            "toxic",
            "severe_toxic",
            "obscene",
            "threat",
            "insult",
            "identity_hate",
        ]
        self.max_length = max_length
        self.chunksize = chunksize

        # Initialize tokenizer
        if tokenizer is None:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        else:
            self.tokenizer = tokenizer

        # Load data
        self._load_data()

    def _load_data(self) -> None:
        """Load data from file."""
        suffix = self.file_path.suffix.lower()

        if suffix == ".parquet":
            self.data = pd.read_parquet(self.file_path)
        elif suffix == ".csv":
            self.data = pd.read_csv(self.file_path)
        else:
            raise ValueError(f"Unsupported file format: {suffix}")

        logger.info("Loaded dataset", samples=len(self.data), path=str(self.file_path))

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.data.iloc[idx]
        text = str(row[self.text_column])

        # Tokenize
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        item = {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
        }

        # Add labels if available
        if all(col in row.index for col in self.label_columns):
            labels = [row[col] for col in self.label_columns]
            item["labels"] = torch.tensor(labels, dtype=torch.float32)

        return item

    def get_labels(self) -> np.ndarray:
        """Get all labels as numpy array."""
        return self.data[self.label_columns].values

    def get_texts(self) -> list[str]:
        """Get all texts as list."""
        return self.data[self.text_column].tolist()


def compute_sample_weights(
    labels: np.ndarray,
    strategy: str = "balanced",
) -> np.ndarray:
    """Compute sample weights for imbalanced data.

    Args:
        labels: Array of labels (num_samples, num_labels)
        strategy: Weighting strategy ('balanced', 'sqrt')

    Returns:
        Array of sample weights
    """
    n_samples, n_labels = labels.shape

    # Compute weight for each label
    label_weights = []
    for i in range(n_labels):
        pos_count = labels[:, i].sum()
        neg_count = n_samples - pos_count

        if pos_count > 0:
            weight = neg_count / pos_count
            if strategy == "sqrt":
                weight = np.sqrt(weight)
        else:
            weight = 1.0

        label_weights.append(weight)

    label_weights = np.array(label_weights)

    # Compute sample weights (max weight across labels)
    sample_weights = np.zeros(n_samples)
    for i in range(n_samples):
        # Weight is based on which labels are positive
        weights = labels[i] * label_weights
        sample_weights[i] = max(weights.max(), 1.0)

    return sample_weights


def create_dataloaders(
    train_dataset: Dataset,
    val_dataset: Dataset | None = None,
    test_dataset: Dataset | None = None,
    batch_size: int = 32,
    eval_batch_size: int = 64,
    num_workers: int = 4,
    use_weighted_sampler: bool = False,
    sample_weights: np.ndarray | None = None,
    pin_memory: bool = True,
) -> dict[str, DataLoader]:
    """Create DataLoaders for training.

    Args:
        train_dataset: Training dataset
        val_dataset: Validation dataset
        test_dataset: Test dataset
        batch_size: Training batch size
        eval_batch_size: Evaluation batch size
        num_workers: Number of worker processes
        use_weighted_sampler: Whether to use weighted sampling
        sample_weights: Sample weights for weighted sampling
        pin_memory: Pin memory for GPU transfer

    Returns:
        Dictionary of DataLoaders
    """
    dataloaders: dict[str, DataLoader] = {}

    # Training sampler
    train_sampler = None
    shuffle = True

    if use_weighted_sampler and sample_weights is not None:
        train_sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(train_dataset),
            replacement=True,
        )
        shuffle = False
        logger.info("Using weighted random sampler")

    # Training DataLoader
    dataloaders["train"] = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )

    # Validation DataLoader
    if val_dataset is not None:
        dataloaders["val"] = DataLoader(
            val_dataset,
            batch_size=eval_batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

    # Test DataLoader
    if test_dataset is not None:
        dataloaders["test"] = DataLoader(
            test_dataset,
            batch_size=eval_batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

    logger.info(
        "Created DataLoaders",
        train_batches=len(dataloaders["train"]),
        val_batches=len(dataloaders.get("val", [])) or None,
        test_batches=len(dataloaders.get("test", [])) or None,
    )

    return dataloaders


def load_datasets(
    train_path: str | Path,
    val_path: str | Path | None = None,
    test_path: str | Path | None = None,
    text_column: str = "comment_text",
    label_columns: list[str] | None = None,
    tokenizer: PreTrainedTokenizer | None = None,
    max_length: int = 256,
    model_name: str = "distilbert-base-uncased",
) -> dict[str, StreamingToxicDataset]:
    """Load datasets from files.

    Args:
        train_path: Path to training data
        val_path: Path to validation data
        test_path: Path to test data
        text_column: Name of text column
        label_columns: List of label column names
        tokenizer: Pre-trained tokenizer
        max_length: Maximum sequence length
        model_name: Model name for tokenizer

    Returns:
        Dictionary of datasets
    """
    # Initialize tokenizer once
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(model_name)

    datasets: dict[str, StreamingToxicDataset] = {}

    # Training dataset
    datasets["train"] = StreamingToxicDataset(
        file_path=train_path,
        text_column=text_column,
        label_columns=label_columns,
        tokenizer=tokenizer,
        max_length=max_length,
    )

    # Validation dataset
    if val_path is not None:
        datasets["val"] = StreamingToxicDataset(
            file_path=val_path,
            text_column=text_column,
            label_columns=label_columns,
            tokenizer=tokenizer,
            max_length=max_length,
        )

    # Test dataset
    if test_path is not None:
        datasets["test"] = StreamingToxicDataset(
            file_path=test_path,
            text_column=text_column,
            label_columns=label_columns,
            tokenizer=tokenizer,
            max_length=max_length,
        )

    return datasets
