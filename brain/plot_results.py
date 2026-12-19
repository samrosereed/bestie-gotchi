
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay

RESULTS_DIR = Path("evaluation/brain")
GRAPH_DIR = RESULTS_DIR / "graphs"
GRAPH_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white"
})

BASELINE = "#94A3B8"
FINETUNED = "#9673C9"
FINAL = "#D88BAD"

with open(RESULTS_DIR / "baseline_metrics.json") as f:
    baseline = json.load(f)

with open(RESULTS_DIR / "finetuned_metrics.json") as f:
    finetuned = json.load(f)

with open(RESULTS_DIR / "finetuned_v2_final_metrics.json") as f:
    final = json.load(f)

models = [
    ("Baseline", baseline, BASELINE),
    ("Fine-tuned V1", finetuned, FINETUNED),
    ("Fine-tuned V2", final, FINAL)
]


# Graph 1: Overall model performance

keys = [
    "json_validity",
    "schema_validity",
    "mood_accuracy",
    "memory_presence_accuracy"
]

labels = [
    "JSON\nValidity",
    "Schema\nValidity",
    "Mood\nAccuracy",
    "Memory Presence\nAccuracy"
]

x = np.arange(len(labels))
width = 0.25

fig, ax = plt.subplots(figsize=(11, 6))

for i, (name, metrics, color) in enumerate(models):
    bars = ax.bar(
        x + (i - 1) * width,
        [metrics[k] * 100 for k in keys],
        width,
        label=name,
        color=color
    )
    ax.bar_label(bars, fmt="%.0f%%", padding=4)

ax.set_xticks(x, labels)
ax.set_ylim(0, 125)
ax.set_ylabel("Accuracy (%)")
ax.set_title(
    "Model Performance Comparison (20 Test Examples)",
    fontweight="bold"
)
ax.legend(loc="upper center", ncol=3)
ax.grid(axis="y", alpha=0.15)
ax.set_axisbelow(True)

fig.tight_layout()
fig.savefig(GRAPH_DIR / "model_comparison.png", dpi=300)
plt.close(fig)


# Graph 2: V1 training and validation loss

train_steps = list(range(10, 201, 10))

train_loss = [
    0.993, 0.362, 0.178, 0.087, 0.056,
    0.057, 0.027, 0.011, 0.004, 0.005,
    0.002, 0.001, 0.000, 0.006, 0.003,
    0.001, 0.005, 0.004, 0.001, 0.000
]

val_steps = [1, 50, 100, 150, 200]
val_loss = [2.165, 1.176, 1.302, 1.318, 1.309]

fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(
    train_steps, train_loss,
    marker="o", markersize=4,
    color=FINETUNED, label="Training loss"
)

ax.plot(
    val_steps, val_loss,
    marker="o", color="#D97757",
    label="Validation loss"
)

ax.axvline(50, linestyle="--", color=BASELINE)

ax.annotate(
    "Lowest validation loss: 1.176",
    xy=(50, 1.176),
    xytext=(65, 1.85),
    arrowprops={"arrowstyle": "->"}
)

ax.set_xlabel("Training Iteration")
ax.set_ylabel("Loss")
ax.set_title(
    "V1 LoRA Fine-tuning: Learning Curves",
    fontweight="bold"
)
ax.legend()
ax.grid(alpha=0.15)

fig.tight_layout()
fig.savefig(GRAPH_DIR / "learning_curves.png", dpi=300)
plt.close(fig)


# Graph 3: V2 training and validation loss
# Recorded values from the V2 training log

v2_train_steps = [10, 50, 100, 200, 400, 600]
v2_train_loss = [0.941, 0.215, 0.076, 0.074, 0.030, 0.019]

v2_val_steps = [
    1, 50, 100, 150, 200, 250, 300,
    350, 400, 450, 500, 550, 600
]

v2_val_loss = [
    2.165, 0.941, 0.965, 1.001, 1.057,
    1.075, 1.088, 1.078, 1.011, 1.100,
    1.070, 1.115, 1.159
]

fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(
    v2_train_steps, v2_train_loss,
    marker="o", color=FINETUNED,
    label="Training loss"
)

ax.plot(
    v2_val_steps, v2_val_loss,
    marker="o", color="#D97757",
    label="Validation loss"
)

ax.axvline(50, linestyle="--", color=BASELINE)

ax.annotate(
    "Lowest validation loss: 0.941",
    xy=(50, 0.941),
    xytext=(110, 1.65),
    arrowprops={"arrowstyle": "->"}
)

ax.set_xlabel("Training Iteration")
ax.set_ylabel("Loss")
ax.set_title(
    "V2 LoRA Fine-tuning: Learning Curves",
    fontweight="bold"
)
ax.legend()
ax.grid(alpha=0.15)

fig.tight_layout()
fig.savefig(GRAPH_DIR / "learning_curves_v2.png", dpi=300)
plt.close(fig)


# Graphs 4-6: Confusion matrices

moods = ["happy", "excited", "sulky", "sleepy"]

baseline_matrix = np.array([
    [5, 0, 0, 0],
    [5, 0, 0, 0],
    [5, 0, 0, 0],
    [5, 0, 0, 0]
])

finetuned_matrix = np.array([
    [5, 0, 0, 0],
    [0, 5, 0, 0],
    [0, 0, 0, 5],
    [0, 0, 0, 5]
])

final_matrix = np.array([
    [5, 0, 0, 0],
    [0, 5, 0, 0],
    [0, 0, 5, 0],
    [0, 0, 0, 5]
])

matrices = [
    ("baseline", "Baseline", baseline_matrix),
    ("finetuned", "Fine-tuned V1", finetuned_matrix),
    ("finetuned_v2_final", "Fine-tuned V2", final_matrix)
]

for filename, title, matrix in matrices:
    fig, ax = plt.subplots(figsize=(7, 6))

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=moods
    )

    display.plot(
        ax=ax,
        cmap="Purples",
        colorbar=False,
        values_format="d",
        im_kw={"vmin": 0, "vmax": 5}
    )

    ax.set_title(
        f"{title}: Confusion Matrix",
        fontweight="bold"
    )
    ax.set_xlabel("Predicted Mood")
    ax.set_ylabel("Expected Mood")

    fig.tight_layout()
    fig.savefig(
        GRAPH_DIR / f"{filename}_confusion_matrix.png",
        dpi=300
    )
    plt.close(fig)


# Graph 7: Per-mood accuracy

fig, ax = plt.subplots(figsize=(10, 6))

x = np.arange(len(moods))
width = 0.25

for i, (name, matrix, color) in enumerate([
    ("Baseline", baseline_matrix, BASELINE),
    ("Fine-tuned V1", finetuned_matrix, FINETUNED),
    ("Fine-tuned V2", final_matrix, FINAL)
]):
    accuracy = (
        matrix.diagonal() /
        matrix.sum(axis=1) * 100
    )

    bars = ax.bar(
        x + (i - 1) * width,
        accuracy,
        width,
        color=color,
        label=name
    )

    ax.bar_label(bars, fmt="%.0f%%", padding=4)

ax.set_xticks(x, moods)
ax.set_ylim(0, 125)
ax.set_ylabel("Accuracy (%)")
ax.set_title(
    "Accuracy by Mood Category",
    fontweight="bold"
)
ax.legend(loc="upper center", ncol=3)
ax.grid(axis="y", alpha=0.15)
ax.set_axisbelow(True)

fig.tight_layout()
fig.savefig(GRAPH_DIR / "per_mood_accuracy.png", dpi=300)
plt.close(fig)


# Graph 8: Dataset expansion

fig, ax = plt.subplots(figsize=(9, 6))

labels = ["Training", "Validation", "Testing"]
x = np.arange(len(labels))
width = 0.34

b1 = ax.bar(
    x - width / 2,
    [160, 20, 20],
    width,
    label="V1 Dataset",
    color=FINETUNED
)

b2 = ax.bar(
    x + width / 2,
    [889, 20, 20],
    width,
    label="V2 Dataset",
    color=FINAL
)

ax.bar_label(b1, padding=4)
ax.bar_label(b2, padding=4)

ax.set_xticks(x, labels)
ax.set_ylim(0, 1100)
ax.set_ylabel("Number of Examples")
ax.set_title(
    "Dataset Expansion: V1 vs. V2",
    fontweight="bold"
)
ax.legend(loc="upper center", ncol=2)
ax.grid(axis="y", alpha=0.15)
ax.set_axisbelow(True)

fig.tight_layout()
fig.savefig(GRAPH_DIR / "dataset_comparison.png", dpi=300)
plt.close(fig)


# Graph 9: V2 checkpoint evaluation
# Results measured on the validation dataset

checkpoints = [100, 200, 400, 600]

mood_accuracy = [75, 100, 95, 100]
memory_accuracy = [100, 100, 100, 100]

fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(
    checkpoints,
    mood_accuracy,
    marker="o",
    linewidth=2,
    color=FINETUNED,
    label="Mood accuracy"
)

ax.plot(
    checkpoints,
    memory_accuracy,
    marker="s",
    linestyle="--",
    linewidth=2,
    color=FINAL,
    label="Memory presence accuracy"
)

ax.set_xticks(checkpoints)
ax.set_ylim(0, 115)
ax.set_xlabel("Training Iteration")
ax.set_ylabel("Accuracy (%)")
ax.set_title(
    "V2 Checkpoint Performance on Validation Set",
    fontweight="bold"
)
ax.legend(loc="lower right")
ax.grid(alpha=0.15)

fig.tight_layout()
fig.savefig(
    GRAPH_DIR / "checkpoint_comparison.png",
    dpi=300
)
plt.close(fig)


print("\nSuccessfully generated evaluation graphs!")

for file in sorted(GRAPH_DIR.glob("*.png")):
    print(file)
