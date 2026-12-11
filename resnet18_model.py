import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

MODES = ["feature_extraction", "partial_fine_tuning", "full_fine_tuning"]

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


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return total, trainable


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for mode in MODES:
        model = build_model(mode=mode, pretrained=True).to(device)

        total, trainable = count_parameters(model)

        sample = torch.randn(4, 3, 128, 128).to(device)

        model.eval()
        with torch.no_grad():
            output = model(sample)

        print(f"\nMode: {mode}")
        print("Output shape:", output.shape)
        print("Total parameters:", f"{total:,}")
        print("Trainable parameters:", f"{trainable:,}")
        print("Device:", device)

        del model
