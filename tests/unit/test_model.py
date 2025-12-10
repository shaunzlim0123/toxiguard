"""Unit tests for model components."""

import pytest
import torch

from src.models.model import FocalLoss, ToxicClassifier, WeightedBCELoss


class TestFocalLoss:
    """Tests for FocalLoss class."""

    def test_focal_loss_initialization(self):
        """Test focal loss initialization."""
        loss_fn = FocalLoss(alpha=0.25, gamma=2.0)
        assert loss_fn.alpha == 0.25
        assert loss_fn.gamma == 2.0

    def test_focal_loss_forward(self):
        """Test focal loss forward pass."""
        loss_fn = FocalLoss(alpha=0.25, gamma=2.0)

        # Create sample inputs
        inputs = torch.randn(4, 6)
        targets = torch.randint(0, 2, (4, 6)).float()

        loss = loss_fn(inputs, targets)

        assert loss.shape == torch.Size([])
        assert loss.item() >= 0

    def test_focal_loss_reduction_none(self):
        """Test focal loss with no reduction."""
        loss_fn = FocalLoss(reduction="none")

        inputs = torch.randn(4, 6)
        targets = torch.randint(0, 2, (4, 6)).float()

        loss = loss_fn(inputs, targets)

        assert loss.shape == (4, 6)

    def test_focal_loss_reduction_sum(self):
        """Test focal loss with sum reduction."""
        loss_fn = FocalLoss(reduction="sum")

        inputs = torch.randn(4, 6)
        targets = torch.randint(0, 2, (4, 6)).float()

        loss = loss_fn(inputs, targets)

        assert loss.shape == torch.Size([])

    def test_focal_loss_easy_vs_hard(self):
        """Test that focal loss down-weights easy examples."""
        loss_fn = FocalLoss(alpha=0.25, gamma=2.0)

        # Easy example: high confidence, correct
        easy_input = torch.tensor([[5.0]])
        easy_target = torch.tensor([[1.0]])

        # Hard example: low confidence
        hard_input = torch.tensor([[0.1]])
        hard_target = torch.tensor([[1.0]])

        easy_loss = loss_fn(easy_input, easy_target)
        hard_loss = loss_fn(hard_input, hard_target)

        # Hard examples should have higher loss
        assert hard_loss > easy_loss


class TestWeightedBCELoss:
    """Tests for WeightedBCELoss class."""

    def test_weighted_bce_initialization(self):
        """Test weighted BCE initialization."""
        weights = torch.tensor([1.0, 2.0, 3.0])
        loss_fn = WeightedBCELoss(class_weights=weights)
        assert loss_fn.class_weights is not None

    def test_weighted_bce_forward(self):
        """Test weighted BCE forward pass."""
        weights = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        loss_fn = WeightedBCELoss(class_weights=weights)

        inputs = torch.randn(4, 6)
        targets = torch.randint(0, 2, (4, 6)).float()

        loss = loss_fn(inputs, targets)

        assert loss.shape == torch.Size([])
        assert loss.item() >= 0

    def test_weighted_bce_no_weights(self):
        """Test weighted BCE without weights."""
        loss_fn = WeightedBCELoss()

        inputs = torch.randn(4, 6)
        targets = torch.randint(0, 2, (4, 6)).float()

        loss = loss_fn(inputs, targets)

        assert loss.shape == torch.Size([])


class TestToxicClassifier:
    """Tests for ToxicClassifier model."""

    @pytest.fixture
    def model(self):
        """Create a small test model."""
        return ToxicClassifier(
            model_name="distilbert-base-uncased",
            num_labels=6,
            dropout=0.3,
        )

    def test_model_initialization(self, model):
        """Test model initialization."""
        assert model.num_labels == 6
        assert model.model_name == "distilbert-base-uncased"

    def test_model_forward(self, model):
        """Test model forward pass."""
        batch_size = 2
        seq_length = 64

        input_ids = torch.randint(0, 1000, (batch_size, seq_length))
        attention_mask = torch.ones(batch_size, seq_length)

        outputs = model(input_ids, attention_mask)

        assert "logits" in outputs
        assert outputs["logits"].shape == (batch_size, 6)

    def test_model_get_probabilities(self, model):
        """Test probability conversion."""
        logits = torch.tensor([[1.0, -1.0, 0.0, 2.0, -2.0, 0.5]])
        probs = model.get_probabilities(logits)

        assert probs.shape == logits.shape
        assert (probs >= 0).all()
        assert (probs <= 1).all()

    def test_model_freeze_encoder(self, model):
        """Test encoder freezing."""
        # Initially unfrozen
        for param in model.encoder.parameters():
            assert param.requires_grad

        # Freeze
        model.freeze_encoder(True)
        for param in model.encoder.parameters():
            assert not param.requires_grad

        # Unfreeze
        model.freeze_encoder(False)
        for param in model.encoder.parameters():
            assert param.requires_grad

    def test_model_get_params(self, model):
        """Test parameter group getters."""
        encoder_params = model.get_encoder_params()
        classifier_params = model.get_classifier_params()

        assert len(encoder_params) > 0
        assert len(classifier_params) > 0
