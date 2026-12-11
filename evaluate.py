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
from resnet18_model import build_model, MODES

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_NAME = "resnet18"
CHECKPOINT_DIR = Path("checkpoints")
RESULTS_DIR = Path("evaluation_results")

THRESHOLD = 0.5
CLASS_NAMES = ["Non-Smile", "Smile"]

def evaluate_model(model, test_loader):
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
            predictions = probabilities > THRESHOLD

            all_labels.extend(labels.cpu().numpy().astype(int))
            all_predictions.extend(predictions.cpu().numpy())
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

def plot_confusion_matrix(labels, predictions, mode):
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
    plt.title(f"Confusion Matrix - {MODEL_NAME} - {mode}")
    plt.tight_layout()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(RESULTS_DIR / f"{MODEL_NAME}_{mode}_confusion_matrix.png", dpi=300)
    plt.show()
    plt.close()

    return cm

def evaluate_checkpoint(mode, test_loader):
    checkpoint_path = CHECKPOINT_DIR / f"{MODEL_NAME}_{mode}_best.pth"

    if not checkpoint_path.exists():
        print(f"Checkpoint not found: {checkpoint_path}")
        return None

    model = build_model(mode=mode, pretrained=True)
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(DEVICE)

    labels, predictions, probabilities = evaluate_model(model, test_loader)

    metrics = calculate_metrics(labels, predictions)
    cm = plot_confusion_matrix(labels, predictions, mode)

    print(f"\nResults: {MODEL_NAME} - {mode}")
    print(pd.Series(metrics).to_string())

    print("\nClassification Report:")
    print(classification_report(labels, predictions, target_names=CLASS_NAMES, zero_division=0))

    pd.DataFrame({
        "true_label": labels,
        "predicted_label": predictions,
        "smile_probability": probabilities
    }).to_csv(RESULTS_DIR / f"{MODEL_NAME}_{mode}_predictions.csv", index=False)

    return {
        "model": MODEL_NAME,
        "mode": mode,
        **metrics,
        "TN": cm[0, 0],
        "FP": cm[0, 1],
        "FN": cm[1, 0],
        "TP": cm[1, 1]
    }


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, test_loader = create_dataloaders()

    all_results = []

    for mode in MODES:
        print("\n" + "=" * 60)
        print(f"Evaluating {MODEL_NAME} - {mode}")
        print("=" * 60)

        result = evaluate_checkpoint(mode, test_loader)

        if result is not None:
            all_results.append(result)

    if all_results:
        results_df = pd.DataFrame(all_results)
        results_df.to_csv(RESULTS_DIR / "comparison_results.csv", index=False)

        print("\nFinal Comparison:")
        print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()















