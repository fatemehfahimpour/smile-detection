from pathlib import Path
import torch

from dataset_dataloader import create_dataloaders
from resnet18_model import build_model, get_optimizer_groups, MODES
from trainer import train_model, DEVICE

MODEL_NAME = "resnet18"
PRETRAINED = True

BACKBONE_LR = 1e-4
HEAD_LR = 1e-3

CHECKPOINT_DIR = Path("checkpoints")


def main():
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    train_loader, val_loader, test_loader = create_dataloaders()
    for mode in MODES:
        print("\n" + "=" * 60)
        print(f"Model: {MODEL_NAME} | Mode: {mode}")
        print("=" * 60)

        model = build_model(mode=mode, pretrained=PRETRAINED)

        # total_params = sum(p.numel() for p in model.parameters())
        # trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        param_groups = get_optimizer_groups(
            model,
            backbone_lr=BACKBONE_LR,
            head_lr=HEAD_LR
        )

        trained_model, history = train_model(
            model=model,
            model_name=MODEL_NAME,
            mode=mode,
            train_loader=train_loader,
            val_loader=val_loader,
            param_groups=param_groups,
            checkpoint_dir=CHECKPOINT_DIR
        )

        del model
        del trained_model

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
