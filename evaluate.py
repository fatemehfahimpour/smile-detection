import torch
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    classification_report
)

from dataset_dataloader import create_dataloaders

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = ["Non-Smile", "Smile"]


def evaluate_model(model, test_loader, threshold=0.5):
    model.eval()

    all_labels = []
    all_predictions = []
    all_probabilities = []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            logits = model(images)
            probabilities = torch.sigmoid(logits)
            predictions = (probabilities >= threshold).int()

            all_labels.extend(labels.cpu().numpy().astype(int))
            all_predictions.extend(predictions.cpu().numpy().astype(int))
            all_probabilities.extend(probabilities.cpu().numpy())

    return all_labels, all_predictions, all_probabilities


def calculate_metrics(labels, predictions):
    return {
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision_score(labels, predictions, zero_division=0),
        "recall": recall_score(labels, predictions, zero_division=0),
        "f1": f1_score(labels, predictions, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(labels, predictions)
    }


def plot_confusion_matrix(labels, predictions, model_name, mode, results_dir):
    cm = confusion_matrix(labels, predictions, labels=[0, 1])

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES
    )

    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title(f"Confusion Matrix - {model_name} - {mode}")
    plt.tight_layout()

    results_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(results_dir / f"{model_name}_{mode}_confusion_matrix.png", dpi=300)
    plt.show()
    plt.close()

    return cm


def evaluate_checkpoint(
        model_name,
        build_model_fn,
        mode,
        test_loader,
        model_kwargs,
        checkpoint_dir,
        results_dir,
        threshold=0.5
):
    mode_name = mode if mode is not None else "default"
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_path = checkpoint_dir / f"{model_name}_{mode_name}_best.pth"

    if not checkpoint_path.exists():
        print(f"Checkpoint not found: {checkpoint_path}")
        return None

    if mode is None:
        model = build_model_fn(**model_kwargs)
    else:
        model = build_model_fn(mode=mode, **model_kwargs)

    checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(DEVICE)

    labels, predictions, probabilities = evaluate_model(model, test_loader, threshold)

    metrics = calculate_metrics(labels, predictions)
    cm = plot_confusion_matrix(labels, predictions, model_name, mode_name, results_dir)

    print(f"\nResults: {model_name} - {mode_name}")
    print(pd.Series(metrics).to_string())

    print("\nClassification Report:")
    print(classification_report(labels, predictions, target_names=CLASS_NAMES, zero_division=0))

    pd.DataFrame({
        "true_label": labels,
        "predicted_label": predictions,
        "smile_probability": probabilities
    }).to_csv(results_dir / f"{model_name}_{mode_name}_predictions.csv", index=False)

    result = {
        "model": model_name,
        "mode": mode_name,
        **metrics,
        "TN": cm[0, 0],
        "FP": cm[0, 1],
        "FN": cm[1, 0],
        "TP": cm[1, 1]
    }

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result


def run_evaluation(
        model_name,
        build_model_fn,
        modes=None,
        model_kwargs=None,
        checkpoint_dir="checkpoints",
        results_dir="evaluation_results",
        threshold=0.5,
        test_loader=None,
        dataloaders=None
):
    model_kwargs = model_kwargs or {}
    checkpoint_dir = Path(checkpoint_dir)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    if test_loader is None:
        if dataloaders is None:
            _, _, test_loader = create_dataloaders()
        else:
            _, _, test_loader = dataloaders

    if modes is None:
        modes = [None]
    elif isinstance(modes, str):
        modes = [modes]
    else:
        modes = list(modes)

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("Device: CPU")

    all_results = []

    for mode in modes:
        mode_name = mode if mode is not None else "default"

        print("\n" + "=" * 60)
        print(f"Evaluating {model_name} - {mode_name}")
        print("=" * 60)

        result = evaluate_checkpoint(
            model_name=model_name,
            build_model_fn=build_model_fn,
            mode=mode,
            test_loader=test_loader,
            model_kwargs=model_kwargs,
            checkpoint_dir=checkpoint_dir,
            results_dir=results_dir,
            threshold=threshold
        )

        if result is not None:
            all_results.append(result)

    if all_results:
        results_df = pd.DataFrame(all_results)
        results_df.to_csv(results_dir / f"{model_name}_comparison_results.csv", index=False)

        print("\nFinal Comparison:")
        print(results_df.to_string(index=False))

    return all_results
