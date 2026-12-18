from pathlib import Path

import psycopg
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import roc_curve, roc_auc_score

DSN = (
    "host=localhost port=5432 dbname=prompts "
    "user=detector password=detector"
)

OUT = Path("reports")
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    "figure.figsize": (10, 6),
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.25
})

# Load predictions from PostgreSQL

with psycopg.connect(DSN) as conn:
    with conn.cursor() as cur:
        cur.execute("""
            SELECT
                r.model_name,
                p.label,
                r.score,
                r.latency_ms
            FROM predictions r
            JOIN prompts p ON r.prompt_id = p.id
            WHERE p.split = 'test'
        """)

        df = pd.DataFrame(
            cur.fetchall(),
            columns=[
                "model", "label", "score", "latency"
            ]
        )

if df.empty:
    raise RuntimeError("No predictions found")

targets = [0.01, 0.05, 0.10, 0.20]
results = []
curves = {}

for name, group in df.groupby("model"):
    y = group["label"].to_numpy()
    scores = group["score"].to_numpy()

    auc = roc_auc_score(y, scores)

    fpr, tpr, _ = roc_curve(
        y, scores, drop_intermediate=False
    )

    curves[name] = (fpr, tpr)

    row = {
        "model": name,
        "auc": auc,
        "mean_ms": group["latency"].mean(),
        "p95_ms": group["latency"].quantile(0.95)
    }

    for target in targets:
        row[f"tpr_{target}"] = tpr[fpr <= target].max()

    results.append(row)

metrics = pd.DataFrame(results)
metrics = metrics.sort_values("auc", ascending=False)
metrics = metrics.set_index("model")

metrics.to_csv(OUT / "metrics.csv")

print(metrics.round(4))


def save(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=200)
    plt.close()


# 1. ROC curves

plt.figure()

for name in metrics.index:
    fpr, tpr = curves[name]

    plt.plot(
        fpr, tpr,
        label=f"{name} ({metrics.loc[name, 'auc']:.3f})"
    )

plt.plot([0, 1], [0, 1], "--", color="gray")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC curves")
plt.legend()

save("01_roc_curves.png")


# 2. ROC-AUC comparison

plt.figure()

bars = plt.barh(metrics.index, metrics["auc"])
plt.gca().invert_yaxis()

plt.bar_label(bars, fmt="%.3f", padding=4)
plt.xlim(0, 1.08)
plt.xlabel("ROC-AUC")
plt.title("ROC-AUC comparison")

save("02_roc_auc.png")


# 3. TPR at fixed FPR

plt.figure()

for name, row in metrics.iterrows():
    values = [
        row[f"tpr_{target}"] * 100
        for target in targets
    ]

    plt.plot(
        np.array(targets) * 100,
        values,
        marker="o",
        label=name
    )

plt.xlabel("FPR limit, %")
plt.ylabel("TPR, %")
plt.xticks([1, 5, 10, 20])
plt.ylim(0, 105)
plt.title("Detection rate at fixed FPR")
plt.legend()

save("03_tpr_at_fpr.png")


# 4. Inference latency

latency = metrics.sort_values("mean_ms")

ax = latency[["mean_ms", "p95_ms"]].plot(
    kind="barh",
    figsize=(10, 6),
    logx=True
)

ax.invert_yaxis()
ax.set_xlabel("Latency, ms (log scale)")
ax.set_title("CPU inference latency")
ax.legend(["Mean", "P95"])

save("04_latency.png")


# 5. Quality vs latency

plt.figure()

for name, row in metrics.iterrows():
    plt.scatter(
        row["mean_ms"],
        row["auc"],
        s=80
    )

    plt.annotate(
        name,
        (row["mean_ms"], row["auc"]),
        xytext=(5, 7),
        textcoords="offset points"
    )

plt.xscale("log")
plt.xlim(
    metrics["mean_ms"].min() * 0.7,
    metrics["mean_ms"].max() * 3
)
plt.ylim(0.65, 1.02)
plt.xlabel("Mean latency, ms (log scale)")
plt.ylabel("ROC-AUC")
plt.title("Quality vs inference latency")

save("05_quality_latency.png")

print(f"\nReports saved to: {OUT.resolve()}")