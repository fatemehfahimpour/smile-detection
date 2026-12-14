from pathlib import Path
import torch

from dataset_dataloader import create_dataloaders
from trainer import train_model, DEVICE


def run_training(
        model_name,
        build_model_fn,
        optimizer_groups_fn,
        modes=None,
        model_kwargs=None,
        optimizer_kwargs=None,
        checkpoint_dir="checkpoints",
        dataloaders=None
):
    model_kwargs = model_kwargs or {}
    optimizer_kwargs = optimizer_kwargs or {}
    checkpoint_dir = Path(checkpoint_dir)

    if dataloaders is None:
        train_loader, val_loader, test_loader = create_dataloaders()
    else:
        train_loader, val_loader, test_loader = dataloaders

    if modes is None:
        modes = [None]
    elif isinstance(modes, str):
        modes = [modes]
    else:
        modes = list(modes)

    results = []

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("Device: CPU")

    for mode in modes:
        mode_name = mode if mode is not None else "default"

        print("\n" + "=" * 60)
        print(f"Model: {model_name} | Mode: {mode_name}")
        print("=" * 60)

        if mode is None:
            model = build_model_fn(**model_kwargs)
        else:
            model = build_model_fn(mode=mode, **model_kwargs)

        model = model.to(DEVICE)

        param_groups = optimizer_groups_fn(model, **optimizer_kwargs)

        trained_model, history = train_model(
            model=model,
            model_name=model_name,
            mode=mode,
            train_loader=train_loader,
            val_loader=val_loader,
            param_groups=param_groups,
            checkpoint_dir=Path(checkpoint_dir)
        )

        results.append({
            "model_name": model_name,
            "mode": mode,
            "history": history,
            "checkpoint": str(checkpoint_dir / f"{model_name}_{mode_name}_best.pth")
        })

        del model
        del trained_model

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return results, test_loader
