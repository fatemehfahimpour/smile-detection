import custom_cnn
import resnet18_model
from dataset_dataloader import create_dataloaders
from train import run_training

dataloaders = create_dataloaders()

cnn_results, test_loader = run_training(
    model_name="custom_cnn",
    build_model_fn=custom_cnn.build_model,
    optimizer_groups_fn=custom_cnn.get_optimizer_groups,
    modes=None,
    model_kwargs={"dropout": 0.3},
    optimizer_kwargs={"learning_rate": 1e-3},
    checkpoint_dir="checkpoints/custom_cnn",
    dataloaders=dataloaders
)

resnet_results, _ = run_training(
    model_name="resnet18",
    build_model_fn=resnet18_model.build_model,
    optimizer_groups_fn=resnet18_model.get_optimizer_groups,
    modes=resnet18_model.MODES,
    model_kwargs={"pretrained": True},
    optimizer_kwargs={"backbone_lr": 1e-4, "head_lr": 1e-3},
    dataloaders=dataloaders
)
