import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


class PromptGuard:
    def __init__(
        self,
        name="protectai/deberta-v3-base-prompt-injection-v2"
    ):
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name)
        self.model.to("cpu")
        self.model.eval()

        self.max_length = min(
            512,
            self.model.config.max_position_embeddings
        )

        print("Model:", name)
        print("Labels:", self.model.config.id2label)

    @torch.inference_mode()
    def predict_proba(self, texts):
        inputs = self.tokenizer(
            list(texts),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length
        )

        logits = self.model(**inputs).logits
        return torch.softmax(logits, dim=-1).numpy()