"""Data validation utilities for quality checks."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ValidationResult:
    """Result of data validation."""

    is_valid: bool
    checks: dict[str, bool] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    statistics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "is_valid": self.is_valid,
            "checks": self.checks,
            "errors": self.errors,
            "warnings": self.warnings,
            "statistics": self.statistics,
        }

    def to_json(self) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict(), indent=2, default=str)


class DataValidator:
    """Validator for toxic content datasets."""

    def __init__(
        self,
        text_column: str = "comment_text",
        label_columns: list[str] | None = None,
        min_text_length: int = 1,
        max_text_length: int = 10000,
        min_samples: int = 100,
        max_null_ratio: float = 0.01,
        max_duplicate_ratio: float = 0.05,
    ):
        """Initialize validator.

        Args:
            text_column: Name of the text column
            label_columns: List of label column names
            min_text_length: Minimum acceptable text length
            max_text_length: Maximum acceptable text length
            min_samples: Minimum number of samples
            max_null_ratio: Maximum acceptable null ratio
            max_duplicate_ratio: Maximum acceptable duplicate ratio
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
        self.min_text_length = min_text_length
        self.max_text_length = max_text_length
        self.min_samples = min_samples
        self.max_null_ratio = max_null_ratio
        self.max_duplicate_ratio = max_duplicate_ratio

    def validate(self, df: pd.DataFrame) -> ValidationResult:
        """Run all validation checks on DataFrame.

        Args:
            df: DataFrame to validate

        Returns:
            ValidationResult with check results
        """
        result = ValidationResult(is_valid=True)

        # Run checks
        self._check_required_columns(df, result)
        self._check_sample_count(df, result)
        self._check_null_values(df, result)
        self._check_duplicates(df, result)
        self._check_text_length(df, result)
        self._check_label_values(df, result)
        self._check_class_distribution(df, result)
        self._compute_statistics(df, result)

        # Determine overall validity
        result.is_valid = all(result.checks.values()) and len(result.errors) == 0

        logger.info(
            "Validation complete",
            is_valid=result.is_valid,
            checks_passed=sum(result.checks.values()),
            checks_failed=len(result.checks) - sum(result.checks.values()),
            errors=len(result.errors),
            warnings=len(result.warnings),
        )

        return result

    def _check_required_columns(
        self,
        df: pd.DataFrame,
        result: ValidationResult,
    ) -> None:
        """Check that required columns exist."""
        required = [self.text_column] + self.label_columns
        missing = [col for col in required if col not in df.columns]

        if missing:
            result.errors.append(f"Missing required columns: {missing}")
            result.checks["required_columns"] = False
        else:
            result.checks["required_columns"] = True

    def _check_sample_count(
        self,
        df: pd.DataFrame,
        result: ValidationResult,
    ) -> None:
        """Check minimum sample count."""
        n_samples = len(df)

        if n_samples < self.min_samples:
            result.errors.append(
                f"Too few samples: {n_samples} < {self.min_samples}"
            )
            result.checks["sample_count"] = False
        else:
            result.checks["sample_count"] = True

    def _check_null_values(
        self,
        df: pd.DataFrame,
        result: ValidationResult,
    ) -> None:
        """Check for null values in important columns."""
        check_columns = [self.text_column] + self.label_columns
        check_columns = [col for col in check_columns if col in df.columns]

        null_ratios = {}
        has_issues = False

        for col in check_columns:
            null_ratio = df[col].isnull().mean()
            null_ratios[col] = null_ratio

            if null_ratio > self.max_null_ratio:
                result.errors.append(
                    f"High null ratio in '{col}': {null_ratio:.2%} > {self.max_null_ratio:.2%}"
                )
                has_issues = True

        result.statistics["null_ratios"] = null_ratios
        result.checks["null_values"] = not has_issues

    def _check_duplicates(
        self,
        df: pd.DataFrame,
        result: ValidationResult,
    ) -> None:
        """Check for duplicate text entries."""
        if self.text_column not in df.columns:
            return

        duplicate_ratio = df[self.text_column].duplicated().mean()
        result.statistics["duplicate_ratio"] = duplicate_ratio

        if duplicate_ratio > self.max_duplicate_ratio:
            result.warnings.append(
                f"High duplicate ratio: {duplicate_ratio:.2%} > {self.max_duplicate_ratio:.2%}"
            )
            result.checks["duplicates"] = False
        else:
            result.checks["duplicates"] = True

    def _check_text_length(
        self,
        df: pd.DataFrame,
        result: ValidationResult,
    ) -> None:
        """Check text length distribution."""
        if self.text_column not in df.columns:
            return

        text_lengths = df[self.text_column].str.len()

        # Check for texts that are too short
        too_short = (text_lengths < self.min_text_length).mean()
        if too_short > 0.01:
            result.warnings.append(
                f"{too_short:.2%} of texts are shorter than {self.min_text_length} characters"
            )

        # Check for texts that are too long
        too_long = (text_lengths > self.max_text_length).mean()
        if too_long > 0.01:
            result.warnings.append(
                f"{too_long:.2%} of texts are longer than {self.max_text_length} characters"
            )

        result.statistics["text_length"] = {
            "mean": float(text_lengths.mean()),
            "std": float(text_lengths.std()),
            "min": int(text_lengths.min()),
            "max": int(text_lengths.max()),
            "median": float(text_lengths.median()),
        }

        result.checks["text_length"] = too_short <= 0.05 and too_long <= 0.05

    def _check_label_values(
        self,
        df: pd.DataFrame,
        result: ValidationResult,
    ) -> None:
        """Check that labels are binary (0 or 1)."""
        has_issues = False

        for col in self.label_columns:
            if col not in df.columns:
                continue

            unique_values = set(df[col].dropna().unique())
            valid_values = {0, 1, 0.0, 1.0}

            invalid = unique_values - valid_values
            if invalid:
                result.errors.append(
                    f"Invalid label values in '{col}': {invalid}"
                )
                has_issues = True

        result.checks["label_values"] = not has_issues

    def _check_class_distribution(
        self,
        df: pd.DataFrame,
        result: ValidationResult,
    ) -> None:
        """Check class distribution for severe imbalance."""
        class_dist = {}

        for col in self.label_columns:
            if col not in df.columns:
                continue

            positive_ratio = df[col].mean()
            class_dist[col] = {
                "positive_ratio": float(positive_ratio),
                "negative_ratio": float(1 - positive_ratio),
                "imbalance_ratio": float(
                    (1 - positive_ratio) / positive_ratio if positive_ratio > 0 else float("inf")
                ),
            }

            # Warn about severe imbalance (> 1:50)
            if positive_ratio > 0 and (1 - positive_ratio) / positive_ratio > 50:
                result.warnings.append(
                    f"Severe class imbalance in '{col}': {(1-positive_ratio)/positive_ratio:.1f}:1"
                )

        result.statistics["class_distribution"] = class_dist
        result.checks["class_distribution"] = True  # Always passes, just warnings

    def _compute_statistics(
        self,
        df: pd.DataFrame,
        result: ValidationResult,
    ) -> None:
        """Compute additional dataset statistics."""
        result.statistics["total_samples"] = len(df)
        result.statistics["columns"] = list(df.columns)

        # Label correlation
        if all(col in df.columns for col in self.label_columns):
            labels_df = df[self.label_columns]
            correlation = labels_df.corr().to_dict()
            result.statistics["label_correlation"] = correlation

            # Multi-label statistics
            label_counts = labels_df.sum(axis=1)
            result.statistics["multi_label"] = {
                "mean_labels_per_sample": float(label_counts.mean()),
                "max_labels_per_sample": int(label_counts.max()),
                "samples_with_no_labels": int((label_counts == 0).sum()),
                "samples_with_multiple_labels": int((label_counts > 1).sum()),
            }

    def validate_file(self, file_path: str | Path) -> ValidationResult:
        """Validate data from file.

        Args:
            file_path: Path to data file

        Returns:
            ValidationResult
        """
        file_path = Path(file_path)
        logger.info("Validating file", path=str(file_path))

        # Load data
        suffix = file_path.suffix.lower()
        if suffix == ".parquet":
            df = pd.read_parquet(file_path)
        elif suffix == ".csv":
            df = pd.read_csv(file_path)
        else:
            raise ValueError(f"Unsupported file format: {suffix}")

        return self.validate(df)

    def validate_splits(
        self,
        train_path: str | Path,
        val_path: str | Path,
        test_path: str | Path,
    ) -> dict[str, ValidationResult]:
        """Validate train/val/test splits.

        Args:
            train_path: Path to training data
            val_path: Path to validation data
            test_path: Path to test data

        Returns:
            Dictionary of validation results
        """
        results = {
            "train": self.validate_file(train_path),
            "val": self.validate_file(val_path),
            "test": self.validate_file(test_path),
        }

        # Check for data leakage
        self._check_data_leakage(train_path, val_path, test_path, results)

        return results

    def _check_data_leakage(
        self,
        train_path: str | Path,
        val_path: str | Path,
        test_path: str | Path,
        results: dict[str, ValidationResult],
    ) -> None:
        """Check for data leakage between splits."""
        # Load texts
        def load_texts(path: Path) -> set[str]:
            suffix = path.suffix.lower()
            if suffix == ".parquet":
                df = pd.read_parquet(path)
            else:
                df = pd.read_csv(path)
            return set(df[self.text_column].dropna().tolist())

        train_texts = load_texts(Path(train_path))
        val_texts = load_texts(Path(val_path))
        test_texts = load_texts(Path(test_path))

        # Check overlaps
        train_val_overlap = len(train_texts & val_texts)
        train_test_overlap = len(train_texts & test_texts)
        val_test_overlap = len(val_texts & test_texts)

        if train_val_overlap > 0:
            results["train"].errors.append(
                f"Data leakage: {train_val_overlap} samples overlap between train and val"
            )
            results["train"].is_valid = False

        if train_test_overlap > 0:
            results["train"].errors.append(
                f"Data leakage: {train_test_overlap} samples overlap between train and test"
            )
            results["train"].is_valid = False

        if val_test_overlap > 0:
            results["val"].warnings.append(
                f"{val_test_overlap} samples overlap between val and test"
            )


def main():
    """Main entry point for data validation."""
    import argparse

    parser = argparse.ArgumentParser(description="Validate toxic content data")
    parser.add_argument("--input", "-i", required=True, help="Input file path")
    parser.add_argument("--output", "-o", help="Output JSON file for results")

    args = parser.parse_args()

    from src.utils.logging import setup_logging

    setup_logging(level="INFO", format_type="console")

    validator = DataValidator()
    result = validator.validate_file(args.input)

    print("\n" + "=" * 50)
    print("VALIDATION RESULT")
    print("=" * 50)
    print(f"Valid: {result.is_valid}")
    print(f"\nChecks:")
    for check, passed in result.checks.items():
        status = "✓" if passed else "✗"
        print(f"  {status} {check}")

    if result.errors:
        print(f"\nErrors ({len(result.errors)}):")
        for error in result.errors:
            print(f"  - {error}")

    if result.warnings:
        print(f"\nWarnings ({len(result.warnings)}):")
        for warning in result.warnings:
            print(f"  - {warning}")

    if args.output:
        with open(args.output, "w") as f:
            f.write(result.to_json())
        print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
