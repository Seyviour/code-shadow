import timm
import torch
from torch import nn
from torch.nn import functional as F


def backbone(name="resnet18", weights=None):
    if weights is not None:
        saved = torch.load(weights, map_location="cpu", weights_only=True)
        name = saved["model"]
    name = "resnet10t.c3_in1k" if name == "resnet10t" else name
    model = timm.create_model(
        name, pretrained=False, num_classes=0, zero_init_last=True
    )
    if weights is not None:
        model.load_state_dict(saved["state_dict"])
    return model


class Supervised(nn.Module):
    def __init__(self, model, classes):
        super().__init__()
        self.backbone = backbone(model)
        self.classifier = nn.Linear(self.backbone.num_features, classes)

    def forward(self, images):
        return self.classifier(self.backbone(images))


class SimSiam(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.backbone = backbone(model)
        self.projection = nn.Sequential(
            nn.Linear(self.backbone.num_features, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, 2048, bias=False),
            nn.BatchNorm1d(2048, affine=False),
        )
        self.prediction = nn.Sequential(
            nn.Linear(2048, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, 2048),
        )

    def forward(self, images):
        projected = self.projection(self.backbone(images))
        return projected, self.prediction(projected)

    def loss(self, first, second):
        z1, p1 = self(first)
        z2, p2 = self(second)
        return (
            -(
                F.cosine_similarity(p1.float(), z2.detach().float()).mean()
                + F.cosine_similarity(p2.float(), z1.detach().float()).mean()
            )
            / 2
        )
