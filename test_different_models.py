import custom_cnn
import resnet18_model
from dataset_dataloader import create_dataloaders
from train import run_training

import pandas as pd

from plot_history import plot_training_history
from resnet18_model import MODES as RESNET_MODES
from dataset_dataloader import create_dataloaders
from resnet18_model import build_model as resnet18_build, MODES as RESNET_MODES
from custom_cnn import build_model as cnn_build
from evaluate import run_evaluation

dataloaders = create_dataloaders()

# cnn_results, test_loader = run_training(
#     model_name="custom_cnn",
#     build_model_fn=custom_cnn.build_model,
#     optimizer_groups_fn=custom_cnn.get_optimizer_groups,
#     modes=None,
#     model_kwargs={"dropout": 0.3},
#     optimizer_kwargs={"learning_rate": 1e-3},
#     checkpoint_dir="checkpoints/custom_cnn",
#     dataloaders=dataloaders
# )
#
# resnet_results, _ = run_training(
#     model_name="resnet18",
#     build_model_fn=resnet18_model.build_model,
#     optimizer_groups_fn=resnet18_model.get_optimizer_groups,
#     modes=resnet18_model.MODES,
#     model_kwargs={"pretrained": True},
#     optimizer_kwargs={"backbone_lr": 1e-4, "head_lr": 1e-3},
#     checkpoint_dir="checkpoints/resnet18",
#     dataloaders=dataloaders
# )


# resnet_results = run_evaluation(
#     model_name="resnet18",
#     build_model_fn=resnet18_build,
#     modes=RESNET_MODES,
#     model_kwargs={"pretrained": True},
#     checkpoint_dir="checkpoints/resnet18",
#     results_dir="evaluation_results/resnet18",
#     dataloaders=dataloaders
# )
#
# cnn_results = run_evaluation(
#     model_name="custom_cnn",
#     build_model_fn=cnn_build,
#     modes=None,
#     model_kwargs={"dropout": 0.3},
#     checkpoint_dir="checkpoints/custom_cnn",
#     results_dir="evaluation_results/custom_cnn",
#     dataloaders=dataloaders
# )
#
# all_results = resnet_results + cnn_results
#
# if all_results:
#     comparison_df = pd.DataFrame(all_results)
#     comparison_df.to_csv("evaluation_results/all_models_comparison.csv", index=False)
#
#     print("\nFinal Model Comparison:")
#     print(comparison_df.to_string(index=False))


plot_training_history(
    model_name="resnet18",
    modes=RESNET_MODES,
    checkpoint_dir="checkpoints/resnet18",
    plots_dir="evaluation_results/history_plots/resnet18"
)

plot_training_history(
    model_name="custom_cnn",
    modes=None,
    checkpoint_dir="checkpoints/custom_cnn",
    plots_dir="evaluation_results/history_plots/custom_cnn"
)
