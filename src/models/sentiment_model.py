import torch
import torch.nn as nn
from transformers import AutoModelForSequenceClassification


class SentimentModel:
    def __init__(self, model_name="distilbert-base-uncased", num_labels=2):
        self.model_name = model_name
        self.num_labels = num_labels
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        print(f"Using device: {self.device}")

    def load_model(self):
        """Load pre-trained model with classification head."""
        print(f"Loading model: {self.model_name}")
        model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=self.num_labels
        )
        model = model.to(self.device)

        # Print parameter count
        total     = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters()
                        if p.requires_grad)
        print(f"Total parameters    : {total:,}")
        print(f"Trainable parameters: {trainable:,}")

        return model