
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


MODEL_NAME = "resnet18"
CHECKPOINT_DIR = Path("checkpoints")
PLOTS_DIR = Path("evaluation_results/history_plots")

MODES = [
    "feature_extraction",
    "partial_fine_tuning",
    "full_fine_tuning"
]


def plot_metric(history, mode, metrics, title, ylabel, filename):
    plt.figure(figsize=(9, 6))

    for metric, label in metrics:
        plt.plot(history["epoch"], history[metric], marker="o", markersize=3, label=label)

    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(f"{MODEL_NAME} - {mode}\n{title}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    output_path = PLOTS_DIR / f"{MODEL_NAME}_{mode}_{filename}.png"
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Saved: {output_path}")


def plot_history(mode):
    history_path = CHECKPOINT_DIR / f"{MODEL_NAME}_{mode}_history.csv"

    if not history_path.exists():
        print(f"History not found: {history_path}")
        return

    history = pd.read_csv(history_path)

    plot_metric(
        history, mode,
        [("train_loss", "Train Loss"), ("val_loss", "Validation Loss")],
        "Loss Curves", "Loss", "loss"
    )

    plot_metric(
        history, mode,
        [("train_accuracy", "Train Accuracy"), ("val_accuracy", "Validation Accuracy")],
        "Accuracy Curves", "Accuracy", "accuracy"
    )

    plot_metric(
        history, mode,
        [("train_f1", "Train F1"), ("val_f1", "Validation F1")],
        "F1 Score Curves", "F1 Score", "f1"
    )

    plot_metric(
        history, mode,
        [("val_balanced_accuracy", "Validation Balanced Accuracy")],
        "Balanced Accuracy", "Balanced Accuracy", "balanced_accuracy"
    )

    if "backbone_lr" in history.columns:
        plot_metric(
            history, mode,
            [("backbone_lr", "Backbone LR"), ("head_lr", "Head LR")],
            "Learning Rate", "Learning Rate", "learning_rate"
        )


def main():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    for mode in MODES:
        print(f"\nPlotting: {mode}")
        plot_history(mode)


if __name__ == "__main__":
    main()
