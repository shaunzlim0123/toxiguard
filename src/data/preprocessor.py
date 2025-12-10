"""Distributed data preprocessing with Dask."""

import re
import unicodedata
from pathlib import Path
from typing import Any

import dask.dataframe as dd
import pandas as pd
from dask.distributed import Client, LocalCluster

from src.utils.logging import get_logger

logger = get_logger(__name__)


class TextCleaner:
    """Text cleaning and normalization utilities."""

    # Regex patterns
    URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
    EMAIL_PATTERN = re.compile(r"\S+@\S+\.\S+")
    HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
    MENTION_PATTERN = re.compile(r"@\w+")
    HASHTAG_PATTERN = re.compile(r"#\w+")
    NEWLINE_PATTERN = re.compile(r"\n+")
    WHITESPACE_PATTERN = re.compile(r"\s+")
    SPECIAL_CHARS_PATTERN = re.compile(r"[^\w\s.,!?;:'\"-]")

    @classmethod
    def clean_text(
        cls,
        text: str,
        remove_urls: bool = True,
        remove_emails: bool = True,
        remove_html: bool = True,
        remove_mentions: bool = True,
        remove_hashtags: bool = False,
        remove_special_chars: bool = False,
        lowercase: bool = True,
        normalize_unicode: bool = True,
    ) -> str:
        """Clean and normalize text.

        Args:
            text: Input text to clean
            remove_urls: Remove URLs
            remove_emails: Remove email addresses
            remove_html: Remove HTML tags
            remove_mentions: Remove @mentions
            remove_hashtags: Remove hashtags
            remove_special_chars: Remove special characters
            lowercase: Convert to lowercase
            normalize_unicode: Normalize unicode characters

        Returns:
            Cleaned text string
        """
        if not isinstance(text, str):
            return ""

        # Normalize unicode
        if normalize_unicode:
            text = unicodedata.normalize("NFKC", text)

        # Remove URLs
        if remove_urls:
            text = cls.URL_PATTERN.sub(" ", text)

        # Remove emails
        if remove_emails:
            text = cls.EMAIL_PATTERN.sub(" ", text)

        # Remove HTML tags
        if remove_html:
            text = cls.HTML_TAG_PATTERN.sub(" ", text)

        # Remove mentions
        if remove_mentions:
            text = cls.MENTION_PATTERN.sub(" ", text)

        # Remove hashtags (keep the word)
        if remove_hashtags:
            text = cls.HASHTAG_PATTERN.sub(" ", text)

        # Remove special characters
        if remove_special_chars:
            text = cls.SPECIAL_CHARS_PATTERN.sub(" ", text)

        # Normalize newlines and whitespace
        text = cls.NEWLINE_PATTERN.sub(" ", text)
        text = cls.WHITESPACE_PATTERN.sub(" ", text)

        # Lowercase
        if lowercase:
            text = text.lower()

        return text.strip()


class DataPreprocessor:
    """Distributed data preprocessing using Dask."""

    def __init__(
        self,
        text_column: str = "comment_text",
        label_columns: list[str] | None = None,
        n_workers: int = 4,
        threads_per_worker: int = 2,
        memory_limit: str = "4GB",
    ):
        """Initialize preprocessor.

        Args:
            text_column: Name of the text column
            label_columns: List of label column names
            n_workers: Number of Dask workers
            threads_per_worker: Threads per worker
            memory_limit: Memory limit per worker
        """
        self.text_column = text_column
        self.label_columns = label_columns or [
            "toxic",
            "severe_toxic",
            "obscene",
            "threat",
            "insult",
            "identity_hate",
        ]
        self.n_workers = n_workers
        self.threads_per_worker = threads_per_worker
        self.memory_limit = memory_limit
        self.client: Client | None = None
        self.text_cleaner = TextCleaner()

    def _start_cluster(self) -> None:
        """Start Dask cluster."""
        if self.client is None:
            cluster = LocalCluster(
                n_workers=self.n_workers,
                threads_per_worker=self.threads_per_worker,
                memory_limit=self.memory_limit,
            )
            self.client = Client(cluster)
            logger.info(
                "Started Dask cluster",
                dashboard_link=self.client.dashboard_link,
                n_workers=self.n_workers,
            )

    def _stop_cluster(self) -> None:
        """Stop Dask cluster."""
        if self.client is not None:
            self.client.close()
            self.client = None
            logger.info("Stopped Dask cluster")

    def load_data(
        self,
        file_path: str | Path,
        file_format: str = "csv",
        **kwargs: Any,
    ) -> dd.DataFrame:
        """Load data as Dask DataFrame.

        Args:
            file_path: Path to data file or directory
            file_format: File format (csv, parquet, json)
            **kwargs: Additional arguments for read function

        Returns:
            Dask DataFrame
        """
        file_path = Path(file_path)
        logger.info("Loading data", path=str(file_path), format=file_format)

        if file_format == "csv":
            df = dd.read_csv(file_path, **kwargs)
        elif file_format == "parquet":
            df = dd.read_parquet(file_path, **kwargs)
        elif file_format == "json":
            df = dd.read_json(file_path, **kwargs)
        else:
            raise ValueError(f"Unsupported file format: {file_format}")

        logger.info("Loaded data", partitions=df.npartitions)
        return df

    def clean_text_column(self, df: dd.DataFrame, **clean_kwargs: Any) -> dd.DataFrame:
        """Clean text column in DataFrame.

        Args:
            df: Input Dask DataFrame
            **clean_kwargs: Arguments passed to TextCleaner.clean_text

        Returns:
            DataFrame with cleaned text
        """
        logger.info("Cleaning text column", column=self.text_column)

        def clean_partition(partition: pd.DataFrame) -> pd.DataFrame:
            partition = partition.copy()
            partition[self.text_column] = partition[self.text_column].apply(
                lambda x: TextCleaner.clean_text(x, **clean_kwargs)
            )
            return partition

        return df.map_partitions(clean_partition)

    def remove_empty_rows(self, df: dd.DataFrame) -> dd.DataFrame:
        """Remove rows with empty text.

        Args:
            df: Input Dask DataFrame

        Returns:
            DataFrame without empty rows
        """
        logger.info("Removing empty rows")
        return df[df[self.text_column].str.len() > 0]

    def remove_duplicates(
        self, df: dd.DataFrame, subset: list[str] | None = None
    ) -> dd.DataFrame:
        """Remove duplicate rows.

        Args:
            df: Input Dask DataFrame
            subset: Columns to consider for duplicate detection

        Returns:
            DataFrame without duplicates
        """
        subset = subset or [self.text_column]
        logger.info("Removing duplicates", columns=subset)
        return df.drop_duplicates(subset=subset)

    def validate_labels(self, df: dd.DataFrame) -> dd.DataFrame:
        """Validate and fix label columns.

        Args:
            df: Input Dask DataFrame

        Returns:
            DataFrame with validated labels
        """
        logger.info("Validating labels", columns=self.label_columns)

        def validate_partition(partition: pd.DataFrame) -> pd.DataFrame:
            partition = partition.copy()
            for col in self.label_columns:
                if col in partition.columns:
                    # Convert to binary (0 or 1)
                    partition[col] = partition[col].fillna(0).astype(int).clip(0, 1)
            return partition

        return df.map_partitions(validate_partition)

    def add_text_features(self, df: dd.DataFrame) -> dd.DataFrame:
        """Add text-based features.

        Args:
            df: Input Dask DataFrame

        Returns:
            DataFrame with additional features
        """
        logger.info("Adding text features")

        def add_features(partition: pd.DataFrame) -> pd.DataFrame:
            partition = partition.copy()
            text_col = partition[self.text_column]

            # Basic text features
            partition["text_length"] = text_col.str.len()
            partition["word_count"] = text_col.str.split().str.len()
            partition["avg_word_length"] = partition["text_length"] / (
                partition["word_count"] + 1
            )

            # Character-level features
            partition["uppercase_ratio"] = text_col.apply(
                lambda x: sum(1 for c in x if c.isupper()) / (len(x) + 1)
            )
            partition["punctuation_count"] = text_col.str.count(r"[.,!?;:]")
            partition["exclamation_count"] = text_col.str.count("!")

            return partition

        return df.map_partitions(add_features)

    def compute_class_weights(self, df: dd.DataFrame) -> dict[str, float]:
        """Compute class weights for imbalanced data.

        Args:
            df: Input Dask DataFrame

        Returns:
            Dictionary of class weights
        """
        logger.info("Computing class weights")

        # Get label counts
        label_counts = {}
        total_samples = len(df)

        for col in self.label_columns:
            positive_count = df[col].sum().compute()
            negative_count = total_samples - positive_count

            # Compute weight using inverse frequency
            if positive_count > 0:
                weight = negative_count / positive_count
            else:
                weight = 1.0

            label_counts[col] = {
                "positive": int(positive_count),
                "negative": int(negative_count),
                "weight": float(weight),
            }

        logger.info("Class weights computed", weights=label_counts)
        return label_counts

    def split_data(
        self,
        df: dd.DataFrame,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        seed: int = 42,
    ) -> tuple[dd.DataFrame, dd.DataFrame, dd.DataFrame]:
        """Split data into train/val/test sets.

        Args:
            df: Input Dask DataFrame
            val_ratio: Validation set ratio
            test_ratio: Test set ratio
            seed: Random seed

        Returns:
            Tuple of (train, val, test) DataFrames
        """
        logger.info(
            "Splitting data",
            val_ratio=val_ratio,
            test_ratio=test_ratio,
        )

        # Convert to pandas for stratified split
        pdf = df.compute()
        n = len(pdf)

        # Shuffle
        pdf = pdf.sample(frac=1, random_state=seed).reset_index(drop=True)

        # Calculate split indices
        test_size = int(n * test_ratio)
        val_size = int(n * val_ratio)

        test_df = pdf[:test_size]
        val_df = pdf[test_size : test_size + val_size]
        train_df = pdf[test_size + val_size :]

        logger.info(
            "Data split complete",
            train_size=len(train_df),
            val_size=len(val_df),
            test_size=len(test_df),
        )

        return (
            dd.from_pandas(train_df, npartitions=self.n_workers),
            dd.from_pandas(val_df, npartitions=1),
            dd.from_pandas(test_df, npartitions=1),
        )

    def save_data(
        self,
        df: dd.DataFrame,
        output_path: str | Path,
        file_format: str = "parquet",
        **kwargs: Any,
    ) -> None:
        """Save DataFrame to disk.

        Args:
            df: Dask DataFrame to save
            output_path: Output path
            file_format: Output format (parquet, csv)
            **kwargs: Additional arguments for write function
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info("Saving data", path=str(output_path), format=file_format)

        if file_format == "parquet":
            df.to_parquet(output_path, **kwargs)
        elif file_format == "csv":
            df.to_csv(output_path, index=False, **kwargs)
        else:
            raise ValueError(f"Unsupported file format: {file_format}")

        logger.info("Data saved successfully")

    def run_pipeline(
        self,
        input_path: str | Path,
        output_dir: str | Path,
        input_format: str = "csv",
        output_format: str = "parquet",
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        add_features: bool = True,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Run full preprocessing pipeline.

        Args:
            input_path: Path to input data
            output_dir: Directory for output files
            input_format: Input file format
            output_format: Output file format
            val_ratio: Validation split ratio
            test_ratio: Test split ratio
            add_features: Whether to add text features
            seed: Random seed

        Returns:
            Dictionary with pipeline statistics
        """
        output_dir = Path(output_dir)

        try:
            self._start_cluster()

            # Load data
            df = self.load_data(input_path, file_format=input_format)
            initial_count = len(df)

            # Clean text
            df = self.clean_text_column(df)

            # Remove empty rows
            df = self.remove_empty_rows(df)

            # Remove duplicates
            df = self.remove_duplicates(df)

            # Validate labels
            df = self.validate_labels(df)

            # Add features
            if add_features:
                df = self.add_text_features(df)

            # Compute class weights
            class_weights = self.compute_class_weights(df)

            final_count = len(df)

            # Split data
            train_df, val_df, test_df = self.split_data(
                df,
                val_ratio=val_ratio,
                test_ratio=test_ratio,
                seed=seed,
            )

            # Save splits
            self.save_data(
                train_df,
                output_dir / f"train.{output_format}",
                file_format=output_format,
            )
            self.save_data(
                val_df,
                output_dir / f"val.{output_format}",
                file_format=output_format,
            )
            self.save_data(
                test_df,
                output_dir / f"test.{output_format}",
                file_format=output_format,
            )

            # Save class weights
            import json

            weights_path = output_dir / "class_weights.json"
            with open(weights_path, "w") as f:
                json.dump(class_weights, f, indent=2)

            stats = {
                "initial_count": initial_count,
                "final_count": final_count,
                "removed_count": initial_count - final_count,
                "train_count": len(train_df),
                "val_count": len(val_df),
                "test_count": len(test_df),
                "class_weights": class_weights,
            }

            logger.info("Pipeline complete", **stats)
            return stats

        finally:
            self._stop_cluster()


def main():
    """Main entry point for data preprocessing."""
    import argparse

    parser = argparse.ArgumentParser(description="Preprocess toxic content data")
    parser.add_argument("--input", "-i", required=True, help="Input file path")
    parser.add_argument("--output", "-o", required=True, help="Output directory")
    parser.add_argument("--format", "-f", default="csv", help="Input format")
    parser.add_argument("--workers", "-w", type=int, default=4, help="Number of workers")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation ratio")
    parser.add_argument("--test-ratio", type=float, default=0.1, help="Test ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    args = parser.parse_args()

    from src.utils.logging import setup_logging

    setup_logging(level="INFO", format_type="console")

    preprocessor = DataPreprocessor(n_workers=args.workers)
    stats = preprocessor.run_pipeline(
        input_path=args.input,
        output_dir=args.output,
        input_format=args.format,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )

    print(f"\nPreprocessing complete!")
    print(f"Initial samples: {stats['initial_count']:,}")
    print(f"Final samples: {stats['final_count']:,}")
    print(f"Train: {stats['train_count']:,} | Val: {stats['val_count']:,} | Test: {stats['test_count']:,}")


if __name__ == "__main__":
    main()
