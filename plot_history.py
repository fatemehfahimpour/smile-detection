import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path


def plot_metric(history, model_name, mode, metrics, title, ylabel, filename, plots_dir):
    plt.figure(figsize=(9, 6))

    for metric, label in metrics:
        if metric in history.columns:
            plt.plot(history["epoch"], history[metric], marker="o", markersize=3, label=label)

    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(f"{model_name} - {mode}\n{title}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    output_path = plots_dir / f"{model_name}_{mode}_{filename}.png"
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Saved: {output_path}")


def plot_history(model_name, mode, checkpoint_dir, plots_dir):
    mode_name = mode if mode is not None else "default"

    history_path = checkpoint_dir / f"{model_name}_{mode_name}_history.csv"

    if not history_path.exists():
        print(f"History not found: {history_path}")
        return False

    history = pd.read_csv(history_path)

    if history.empty:
        print(f"History is empty: {history_path}")
        return False

    plots_dir.mkdir(parents=True, exist_ok=True)

    plot_metric(
        history, model_name, mode_name,
        [("train_loss", "Train Loss"), ("val_loss", "Validation Loss")],
        "Loss Curves", "Loss", "loss", plots_dir
    )

    plot_metric(
        history, model_name, mode_name,
        [("train_accuracy", "Train Accuracy"), ("val_accuracy", "Validation Accuracy")],
        "Accuracy Curves", "Accuracy", "accuracy", plots_dir
    )

    plot_metric(
        history, model_name, mode_name,
        [("train_f1", "Train F1"), ("val_f1", "Validation F1")],
        "F1 Score Curves", "F1 Score", "f1", plots_dir
    )

    plot_metric(
        history, model_name, mode_name,
        [("val_balanced_accuracy", "Validation Balanced Accuracy")],
        "Balanced Accuracy", "Balanced Accuracy", "balanced_accuracy", plots_dir
    )

    lr_columns = [col for col in history.columns if col.startswith("lr_group_")]

    if lr_columns:
        plot_metric(
            history, model_name, mode_name,
            [(col, col.replace("_", " ").title()) for col in lr_columns],
            "Learning Rate", "Learning Rate", "learning_rate", plots_dir
        )

    elif "backbone_lr" in history.columns and "head_lr" in history.columns:
        plot_metric(
            history, model_name, mode_name,
            [("backbone_lr", "Backbone LR"), ("head_lr", "Head LR")],
            "Learning Rate", "Learning Rate", "learning_rate", plots_dir
        )

    return True


def plot_training_history(
        model_name,
        modes=None,
        checkpoint_dir="checkpoints",
        plots_dir="evaluation_results/history_plots"
):
    checkpoint_dir = Path(checkpoint_dir)
    plots_dir = Path(plots_dir)

    if modes is None:
        modes = [None]
    elif isinstance(modes, str):
        modes = [modes]
    else:
        modes = list(modes)

    results = {}

    for mode in modes:
        mode_name = mode if mode is not None else "default"

        print("\n" + "=" * 50)
        print(f"Plotting: {model_name} - {mode_name}")
        print("=" * 50)

        results[mode_name] = plot_history(
            model_name=model_name,
            mode=mode,
            checkpoint_dir=checkpoint_dir,
            plots_dir=plots_dir
        )

    return results
