import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

# MODES = ["feature_extraction", "partial_fine_tuning", "full_fine_tuning"]
MODES = ["full_fine_tuning"]



class ResNet18Smile(nn.Module):
    def __init__(self, mode="feature_extraction", pretrained=True):
        super().__init__()

        if mode not in MODES:
            raise ValueError(f"Invalid mode: {mode}")

        self.mode = mode
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = resnet18(weights=weights)

        # Freeze all backbone layers initially.
        for param in self.backbone.parameters():
            param.requires_grad = False

        # Configure trainable layers.
        if mode == "partial_fine_tuning":
            for param in self.backbone.layer4.parameters():
                param.requires_grad = True

        elif mode == "full_fine_tuning":
            for param in self.backbone.parameters():
                param.requires_grad = True

        # Replace the original classification layer.
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, 1)

        # The new classification layer must always be trainable.
        for param in self.backbone.fc.parameters():
            param.requires_grad = True

    def forward(self, x):
        return self.backbone(x).squeeze(1)

    def train(self, mode=True):
        super().train(mode)

        # Keep frozen layers and their BatchNorm statistics fixed.
        if self.mode == "feature_extraction":
            self.backbone.eval()
            self.backbone.fc.train(mode)

        elif self.mode == "partial_fine_tuning":
            self.backbone.eval()
            self.backbone.layer4.train(mode)
            self.backbone.fc.train(mode)

        return self


def build_model(mode="feature_extraction", pretrained=True):
    return ResNet18Smile(mode=mode, pretrained=pretrained)


def get_optimizer_groups(model, backbone_lr=1e-4, head_lr=1e-3):
    # using different learning rates for backbone and head
    backbone_params = []
    head_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        if name.startswith("backbone.fc."):
            head_params.append(param)
        else:
            backbone_params.append(param)

    param_groups = []

    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": backbone_lr})

    if head_params:
        param_groups.append({"params": head_params, "lr": head_lr})

    return param_groups


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
