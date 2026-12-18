from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression


class MiniLMClassifier:
    def __init__(self):
        self.encoder = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2",
            device="cpu"
        )

        self.classifier = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        )

    def fit(self, texts, labels):
        embeddings = self.encoder.encode(
            list(texts),
            batch_size=32,
            show_progress_bar=True,
            normalize_embeddings=True
        )

        self.classifier.fit(embeddings, labels)
        return self

    def predict_proba(self, texts):
        embeddings = self.encoder.encode(
            list(texts),
            show_progress_bar=False,
            normalize_embeddings=True
        )

        return self.classifier.predict_proba(embeddings)
