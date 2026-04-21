import torch
import numpy as np
import torchvision.transforms as transforms
from sklearn.linear_model import LinearRegression

from model_loader import load_models

labels = [
"Infiltration","Effusion","Atelectasis","Nodule",
"Pneumothorax","Consolidation","Mass"
]

dense,res,eff = load_models()

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485],[0.229])
])


def predict_image(image):

    image = transform(image).unsqueeze(0)

    with torch.no_grad():

        p1 = torch.sigmoid(dense(image))
        p2 = torch.sigmoid(res(image))
        p3 = torch.sigmoid(eff(image))

        pred = 0.2*p1 + 0.5*p3 + 0.3*p2

    return pred.numpy()[0]


def compute_slope(values):

    visits = np.arange(len(values)).reshape(-1,1)

    model = LinearRegression()
    model.fit(visits, values)

    return model.coef_[0]