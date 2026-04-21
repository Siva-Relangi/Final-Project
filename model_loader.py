import torch
import torch.nn as nn
from torchvision.models import densenet121, resnet50, efficientnet_b3

DEVICE = torch.device("cpu")

def build_densenet():
    model = densenet121(weights=None)
    num = model.classifier.in_features
    model.classifier = nn.Linear(num,7)
    return model

def build_resnet():
    model = resnet50(weights=None)
    num = model.fc.in_features
    model.fc = nn.Linear(num,7)
    return model

def build_efficientnet():
    model = efficientnet_b3(weights=None)
    num = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num,7)
    return model


def load_models(model_path="best_ensemble_models.pt"):

    checkpoint = torch.load(model_path, map_location=DEVICE)

    dense = build_densenet()
    dense.load_state_dict(checkpoint["densenet"])

    res = build_resnet()
    res.load_state_dict(checkpoint["resnet"])

    eff = build_efficientnet()
    eff.load_state_dict(checkpoint["efficientnet"])

    dense.eval()
    res.eval()
    eff.eval()

    return dense, res, eff
