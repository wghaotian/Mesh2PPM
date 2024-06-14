import torch
from src.math_helpers import compute_rotation_matrix_from_ortho6d, get_rotation_matrix_from_quaternion
import numpy as np


class GeodesicLoss6D(torch.nn.Module):
    def __init__(self, eps=1e-7):
        super().__init__()
        self.eps = eps

    def forward(self, target, prediction):
        prediction = compute_rotation_matrix_from_ortho6d(prediction.view(prediction.shape[0], -1, 6))
        with torch.no_grad():
            target = get_rotation_matrix_from_quaternion(target.view(target.shape[0], -1, 4))
        m = torch.matmul(prediction, target.transpose(2, 3))

        cos = (m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2] - 1) / 2
        theta = torch.acos(torch.clamp(cos, -1 + self.eps, 1 - self.eps))

        return torch.mean(theta)


class ScaleLoss(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.loss = torch.nn.MSELoss()

    def forward(self, target, prediction):

        return self.loss(target, prediction)


class ShapeKeysLoss(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.loss = torch.nn.MSELoss()

    def forward(self, target, prediction):

        return self.loss(target, prediction)


class LocationLoss(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.loss = torch.nn.MSELoss()

    def forward(self, target, prediction):

        return self.loss(target, prediction)
