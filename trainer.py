
import torch
import pandas as pd
from pathlib import Path
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, balanced_accuracy_score

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EPOCHS = 30
PATIENCE = 7
MIN_DELTA = 0.0001
WEIGHT_DECAY = 1e-4
THRESHOLD = 0.5


def calculate_metrics(labels, predictions):
    return {
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision_score(labels, predictions, zero_division=0),
        "recall": recall_score(labels, predictions, zero_division=0),
        "f1": f1_score(labels, predictions, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(labels, predictions)
    }


def run_epoch(model, loader, criterion, optimizer=None):
    # in validation optimizer is none
    is_training = optimizer is not None

    if is_training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    all_labels = []
    all_predictions = []

    context = torch.enable_grad() if is_training else torch.no_grad()
    with context:
        for images, labels in loader:
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            if is_training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = criterion(logits, labels)

            if is_training:
                loss.backward()
                optimizer.step()

            predictions = (torch.sigmoid(logits) >= THRESHOLD).float()

            total_loss += loss.item() * images.size(0)
            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())

    epoch_loss = total_loss / len(loader.dataset)
    metrics = calculate_metrics(all_labels, all_predictions)
    return epoch_loss, metrics


def train_model(model, model_name, mode, train_loader, val_loader, param_groups, checkpoint_dir):
    model = model.to(DEVICE)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = AdamW(param_groups, weight_decay=WEIGHT_DECAY)

    scheduler = ReduceLROnPlateau( # کاهش نرخ یادگیری بر اساس فلات
        optimizer,
        mode="min",
        factor=0.5,
        patience=2
    )

    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    mode = mode if mode is not None else "default"

    checkpoint_path = checkpoint_dir / f"{model_name}_{mode}_best.pth"
    history_path = checkpoint_dir / f"{model_name}_{mode}_history.csv"

    best_val_loss = float("inf")
    patience_counter = 0
    history = []

    for epoch in range(EPOCHS):
        train_loss, train_metrics = run_epoch(
            model, train_loader, criterion, optimizer
        )
        val_loss, val_metrics = run_epoch(
            model, val_loader, criterion
        )

        scheduler.step(val_loss)
        current_lr = [group["lr"] for group in optimizer.param_groups]

        epoch_info = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_accuracy": train_metrics["accuracy"],
            "val_accuracy": val_metrics["accuracy"],
            "train_f1": train_metrics["f1"],
            "val_f1": val_metrics["f1"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_balanced_accuracy": val_metrics["balanced_accuracy"]
        }

        history.append(epoch_info)

        print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")
        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        print(f"Train Accuracy: {train_metrics['accuracy']:.4f} | Val Accuracy: {val_metrics['accuracy']:.4f}")
        print(f"Val F1: {val_metrics['f1']:.4f} | Val Balanced Accuracy: {val_metrics['balanced_accuracy']:.4f}")
        print(f"Learning Rates: {current_lr}")

        if val_loss < best_val_loss - MIN_DELTA:
            best_val_loss = val_loss
            patience_counter = 0

            torch.save({
                "epoch": epoch + 1,
                "model_name": model_name,
                "mode": mode,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_loss": best_val_loss,
                "val_metrics": val_metrics,
                "threshold": THRESHOLD
            }, checkpoint_path)

            print("Best model saved.")
        else:
            patience_counter += 1
            print(f"Early Stopping Counter: {patience_counter}/{PATIENCE}")

        if patience_counter >= PATIENCE:
            print("Early Stopping triggered.")
            break

    pd.DataFrame(history).to_csv(history_path, index=False)

    checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    print(f"\nTraining completed. Best Validation Loss: {best_val_loss:.4f}")

    return model, history















