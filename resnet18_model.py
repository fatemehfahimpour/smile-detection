import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

MODES = ["feature_extraction", "partial_fine_tuning", "full_fine_tuning"]

class ResNet18Smile(nn.Module):
    def __init__(self, mode="feature_extraction", pretrained=True):
        super().__init__()

        if mode not in MODES:
            raise ValueError("Invalid mode!")

        self.mode = mode
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = resnet18(weights=weights)

        if mode == "feature_extraction": # Reuse pre-extracted features from the pretrained model.
            for param in self.backbone.parameters():
                param.requires_grad = False # Freeze backbone weights.

        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, 1)

        if mode == "feature_extraction":
            for param in self.backbone.fc.parameters():
                param.requires_grad = True # unfreeze fc layer to be learnable

    def forward(self, x):
        x = self.backbone(x).squeeze()
        return x

    def train(self, mode=True):
        super().train(mode)

        if self.mode == "feature_extraction":
            self.backbone.eval()
            self.backbone.fc.train(mode)
        return self

def build_model(mode="fine_tuning", pretrained=True):
    return ResNet18Smile(mode=mode, pretrained=pretrained)


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return total, trainable





if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for mode in ["feature_extraction", "fine_tuning"]:
        model = build_model(mode=mode, pretrained=True).to(device)

        total, trainable = count_parameters(model)

        sample = torch.randn(4, 3, 128, 128).to(device)
        output = model(sample)

        print(f"\nMode: {mode}")
        # print("Output shape:", output.shape)
        print("Total parameters:", total)
        print("Trainable parameters:", trainable)
        print("Device:", device)

        del model
