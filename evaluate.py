import time
import numpy as np
import psycopg
import pandas as pd
from models.minilm import MiniLMClassifier
from models.prompt_guard import PromptGuard
from models.dae import DAEClassifier
from sklearn.metrics import roc_curve

from sklearn.metrics import (
    roc_auc_score,
    classification_report,
    confusion_matrix
)

from models.classical import build_model

DSN = (
    "host=localhost port=5432 "
    "dbname=prompts user=detector password=detector"
)


def load_data(split):
    with psycopg.connect(DSN) as conn:
        rows = conn.execute(
            """
            SELECT id, text, label
            FROM prompts
            WHERE split = %s
            ORDER BY id
            """,
            (split,)
        ).fetchall()

    return pd.DataFrame(
        rows, columns=["id", "text", "label"]
    )


def save_predictions(model_name, ids, scores, latencies):
    rows = [
        (int(i), model_name, float(s), float(t))
        for i, s, t in zip(ids, scores, latencies)
    ]

    with psycopg.connect(DSN) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "DELETE FROM predictions WHERE model_name = %s",
                (model_name,)
            )

            cur.executemany(
                """
                INSERT INTO predictions
                (prompt_id, model_name, score, latency_ms)
                VALUES (%s, %s, %s, %s)
                """,
                rows
            )

def print_tpr_at_fpr(labels, scores):
    fpr, tpr, thresholds = roc_curve(
        labels, scores, drop_intermediate=False
    )

    for target in [0.01, 0.05, 0.10, 0.20]:
        mask = fpr <= target
        best_tpr = tpr[mask].max()

        print(
            f"TPR @ FPR <= {target:.0%}: "
            f"{best_tpr:.2%}"
        )

def evaluate(model_name, model, test, threshold=0.5):
    scores = []
    latencies = []


    def score_text(text):
        if hasattr(model, "score_samples"):
            return model.score_samples([text])[0]
        return model.predict_proba([text])[0, 1]

    score_text(test["text"].iloc[0])

    for text in test["text"]:
        start = time.perf_counter()
        score = score_text(text)
        latency = (time.perf_counter() - start) * 1000

        scores.append(score)
        latencies.append(latency)

    scores = np.array(scores)
    predictions = (scores >= threshold).astype(int)

    print(f"\nModel: {model_name}")
    print("ROC-AUC:", roc_auc_score(test["label"], scores))
    print(classification_report(test["label"], predictions))
    print_tpr_at_fpr(test["label"], scores)
    print("Mean latency, ms:", np.mean(latencies))
    print("P95 latency, ms:", np.percentile(latencies, 95))

    save_predictions(
        model_name, test["id"], scores, latencies
    )


if __name__ == "__main__":
    train = load_data("train")
    test = load_data("test")

    model = build_model()

    start = time.perf_counter()
    model.fit(train["text"], train["label"])
    print("Training time, sec:", time.perf_counter() - start)

    evaluate("TF-IDF + LR", model, test)

    model = MiniLMClassifier()

    start = time.perf_counter()
    model.fit(train["text"], train["label"])
    print("Training time, sec:", time.perf_counter() - start)

    evaluate("MiniLM + LR", model, test)

    model = PromptGuard()
    evaluate("ProtectAI DeBERTa", model, test)

    model = DAEClassifier()

    start = time.perf_counter()
    model.fit(train["text"], train["label"])
    print("Training time, sec:", time.perf_counter() - start)

    evaluate("1DcnnDAE", model, test, threshold=model.threshold)

    model = PromptGuard("marklkelly/bert-tiny-injection-detector")
    evaluate("BERT Tiny Guard", model, test)

    model = PromptGuard("Horizon-Labs/prompt-injection-guard-small")
    evaluate("Horizon Guard Small", model, test)
