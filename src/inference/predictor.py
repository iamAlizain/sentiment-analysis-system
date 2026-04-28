import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class SentimentPredictor:
    def __init__(self, model_path="models/checkpoints/best"):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        print(f"Loading model from: {model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model     = AutoModelForSequenceClassification.from_pretrained(
            model_path
        )
        self.model.to(self.device)
        self.model.eval()
        self.labels = ["NEGATIVE", "POSITIVE"]
        print("Model loaded successfully!")

    def predict(self, text: str) -> dict:
        """Predict sentiment for a single text."""
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=128,
            padding=True
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            logits = self.model(**inputs).logits

        probs    = F.softmax(logits, dim=-1)[0]
        label_id = probs.argmax().item()

        return {
            "label":      self.labels[label_id],
            "score":      round(probs[label_id].item(), 4),
            "all_scores": {
                "NEGATIVE": round(probs[0].item(), 4),
                "POSITIVE": round(probs[1].item(), 4)
            }
        }

    def predict_batch(self, texts: list) -> list:
        """Predict sentiment for a list of texts."""
        return [self.predict(text) for text in texts]