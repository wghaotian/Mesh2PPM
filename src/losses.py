import torch
from src.math_helpers import compute_rotation_matrix_from_ortho6d, get_rotation_matrix_from_quaternion
import numpy as np


class GeodesicLoss6D(torch.nn.Module):
    def __init__(self, eps=1e-7):
        super().__init__()
        self.eps = eps

    def forward(self, prediction, target):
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

    def forward(self, prediction, target):
        # prediction = (prediction - torch.mean(prediction)) / torch.std(prediction)
        # target = (target - torch.mean(target)) / torch.std(target)

        return self.loss(prediction, target)


class ShapeKeysLoss(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.loss = torch.nn.MSELoss()

    def forward(self, prediction, target):
        # prediction = (prediction - torch.mean(prediction)) / torch.std(prediction)
        # target = (target - torch.mean(target)) / torch.std(target)

        return self.loss(prediction, target)


class LocationLoss(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.loss = torch.nn.MSELoss()

    def forward(self, prediction, target):
        # prediction = (prediction - torch.mean(prediction)) / torch.std(prediction)
        # target = (target - torch.mean(target)) / torch.std(target)

        return self.loss(prediction, target)


class CombinedLoss(torch.nn.Module):
    def __init__(self, parameters_to_estimate, location_parameters, rotation_parameters, shape_keys_parameters,
                 scale_parameters, way_to_combine_loss, eps=1e-7):
        super().__init__()

        self.parameters_to_estimate = parameters_to_estimate
        self.way_to_combine = way_to_combine_loss
        # possible parameters for way_to_combine:
        # sum, sum_divided_by_max, sum_divided_by_max_geol_squared, sum_divided_by_goal

        try:
            self.location_parameters_index = [parameters_to_estimate.index(item) for item in location_parameters]
        except:
            self.location_parameters_index = []
        try:
            self.rotation_parameters_index = [parameters_to_estimate.index(item) for item in rotation_parameters]
        except:
            self.rotation_parameters_index = []
        try:
            self.shape_keys_parameters_index = [parameters_to_estimate.index(item) for item in shape_keys_parameters]
        except:
            self.shape_keys_parameters_index = []
        try:
            self.scale_parameters_index = [parameters_to_estimate.index(item) for item in scale_parameters]
        except:
            self.scale_parameters_index = []

        self.rotation_loss = GeodesicLoss6D()
        self.location_loss = LocationLoss()
        self.shape_keys_loss = ShapeKeysLoss()
        self.scale_loss = ScaleLoss()

    def forward(self, prediction, target, weights):

        loss = 0
        if self.way_to_combine == "sum_divided_by_max":
            # divided by max given from data generation. Update value if you change the data generation scale!
            weights = [1 / 9, 1, 1 / (1.6**2), 1/np.pi]  # [location,  shape key, scale, rotation]

        elif self.way_to_combine == "sum_divided_by_max_geol_squared":
            # divided by max given from data generation. Update value if you change the data generation scale!
            # rotation loss is squared to match the distribution of mse.
            weights = [1 / 9, 1, 1 / (1.6**2), 1/(np.pi**2)]  # [location,  shape key, scale, rotation]

        elif self.way_to_combine == "sum":
            weights = [1, 1, 0.1, 1]  # [location,  shape key, scale, rotation]

        elif self.way_to_combine == "sum_divided_by_goal":
            # divided by 5 percent quantile from the distribution of the losses on the generated data
            # did not work well
            weights = [1/0.01, 1/0.0009, 1/0.0016, 1/0.5]  # [location,  shape key, scale, rotation]

        elif self.way_to_combine == "GradNorm":
            # weights will be updated in every epoch in train.py
            weights = weights
        else:
            raise ValueError("not valid way_to_combine_loss method")

        if len(self.location_parameters_index) > 0:
            location_prediction = prediction[:, :len(self.location_parameters_index)]
            location_target = target[:, self.location_parameters_index]
            location_loss = weights[0] * self.location_loss(location_prediction, location_target)

            loss += location_loss
        else:
            location_loss = torch.nan

        if len(self.shape_keys_parameters_index) > 0:
            shape_keys_prediction = prediction[:,
                                    len(self.location_parameters_index):len(self.location_parameters_index) + len(
                                        self.shape_keys_parameters_index)]
            shape_keys_target = target[:, self.shape_keys_parameters_index]
            shape_keys_loss = weights[1] * self.shape_keys_loss(shape_keys_prediction, shape_keys_target)

            loss += shape_keys_loss
        else:
            shape_keys_loss = torch.nan

        if len(self.scale_parameters_index) > 0:
            scale_prediction = prediction[:,
                               len(self.location_parameters_index) + len(self.shape_keys_parameters_index):len(
                                   self.location_parameters_index) + len(self.shape_keys_parameters_index) + len(
                                   self.scale_parameters_index)]
            scale_target = target[:, self.scale_parameters_index]
            scale_loss = weights[2] * self.scale_loss(scale_prediction, scale_target)

            loss += scale_loss
        else:
            scale_loss = torch.nan

        if len(self.rotation_parameters_index) > 0:
            rotation_prediction = prediction[:,
                                  len(self.location_parameters_index) + len(self.shape_keys_parameters_index) + len(
                                      self.scale_parameters_index):]
            rotation_target = target[:, self.rotation_parameters_index]

            if self.way_to_combine == "sum_divided_by_max_geol_squared":
                rotation_loss = weights[3] * ((self.rotation_loss(rotation_prediction, rotation_target))**2)
            else:
                rotation_loss = weights[3] * (self.rotation_loss(rotation_prediction, rotation_target))

            loss += rotation_loss
        else:
            rotation_loss = torch.nan

        return loss, location_loss, shape_keys_loss, scale_loss, rotation_loss
