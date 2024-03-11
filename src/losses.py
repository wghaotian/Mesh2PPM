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


class CombinedLoss(torch.nn.Module):
    def __init__(self, parameters_to_estimate, location_parameters, rotation_parameters, shape_keys_parameters,
                 scale_parameters, way_to_combine_loss, parameters_to_estimate_type):
        super().__init__()

        self.parameters_to_estimate = parameters_to_estimate
        self.parameters_to_estimate_type = parameters_to_estimate_type
        self.way_to_combine = way_to_combine_loss
        # possible parameters for way_to_combine:
        # sum, sum_divided_by_max, sum_divided_by_max_geol_squared, sum_divided_by_goal

        self.location_parameters_index = [parameters_to_estimate.index(item) for item in location_parameters if 'Parent' not in item]
        self.rotation_parameters_index = [parameters_to_estimate.index(item) for item in rotation_parameters if 'Parent' not in item]
        self.shape_keys_parameters_index = [parameters_to_estimate.index(item) for item in shape_keys_parameters if 'Parent' not in item]
        self.scale_parameters_index = [parameters_to_estimate.index(item) for item in scale_parameters if 'Parent' not in item]

        self.rotation_loss = GeodesicLoss6D()
        self.location_loss = LocationLoss()
        self.shape_keys_loss = ShapeKeysLoss()
        self.scale_loss = ScaleLoss()

        if self.parameters_to_estimate_type == "all" or self.parameters_to_estimate_type == "all_global":
            self.location_parameters_global_index = [parameters_to_estimate.index(item) for item in location_parameters if 'Parent'  in item]
            self.rotation_parameters_global_index = [parameters_to_estimate.index(item) for item in rotation_parameters if 'Parent' in item]
            self.scale_parameters_global_index = [parameters_to_estimate.index(item) for item in scale_parameters if 'Parent' in item]

            self.rotation_global_loss = GeodesicLoss6D()
            self.location_global_loss = LocationLoss()
            self.scale_global_loss = ScaleLoss()

        if self.way_to_combine == "sum_divided_by_max":
            # divided by max given from data generation. Update value if you change the data generation scale!
            if self.parameters_to_estimate_type == "all":
                self.weights = [1, 1, 1, 1/9, 1, 1/(1.6**2), 1/np.pi]  # [global location, global scale, global rotation, local location, shape keys, local scale, local rotation]
            else:
                self.weights = [1/9, 1, 1/(1.6**2), 1/np.pi]  # [local location, shape keys, local scale, local rotation]

        elif self.way_to_combine == "sum_divided_by_max_geol_squared":
            # divided by max given from data generation. Update value if you change the data generation scale!
            # rotation loss is squared to match the distribution of mse.
            if self.parameters_to_estimate_type == "all":
                self.weights = [1, 1, 1, 1/9, 1, 1/(1.6**2), 1/np.pi]  # [global location, global scale, global rotation, local location, shape keys, local scale, local rotation]
            else:
                self.weights = [1/9, 1, 1/(1.6**2), 1/(np.pi**2)]  # [local location, shape keys, local scale, local rotation]

        elif self.way_to_combine == "sum":
            if self.parameters_to_estimate_type == "all":
                self.weights = [1, 1, 1, 1, 1, 0.1, 1]  # [global location, global scale, global rotation, local location, shape keys, local scale, local rotation]
            else:
                self.weights = [1, 1, 0.1, 1]  # [local location, shape keys, local scale, local rotation]

        elif self.way_to_combine == "sum_divided_by_goal":
            # divided by 5 percent quantile from the distribution of the losses on the generated data
            # did not work well
            if self.parameters_to_estimate_type == "all":
                self.weights = [1, 1, 1, 1/0.01, 1/0.0009, 1/0.0016, 1/0.5]  # [global location, global scale, global rotation, local location, shape keys, local scale, local rotation]
            else:
                self.weights = [1/0.01, 1/0.0009, 1/0.0016, 1/0.5]  # [local location, shape keys, local scale, local rotation]
        elif self.way_to_combine == "GradNorm":
            # weights will be updated in every epoch in train.py
            self.weights = np.nan
        else:
            raise ValueError("not valid way_to_combine_loss method")

    def forward(self, target, prediction, weights):

        loss = 0
        if self.parameters_to_estimate_type == "all":
            if self.way_to_combine != "GradNorm":
                weights = self.weights

            location_global_prediction = prediction[:, :len(self.location_parameters_global_index)]
            location_global_target = target[:, self.location_parameters_global_index]
            location_global_loss = weights[0] * self.location_loss(location_global_target, location_global_prediction)

            loss += location_global_loss

            start = len(self.location_parameters_global_index)
            end = len(self.location_parameters_global_index)+len(self.location_parameters_index)
            
            location_prediction = prediction[:, start:end]
            location_target = target[:, self.location_parameters_index]
            location_loss = weights[3] * self.location_loss(location_target, location_prediction)

            loss += location_loss

            start = end
            end = start + len(self.shape_keys_parameters_index)

            shape_keys_prediction = prediction[:, start:end]
            shape_keys_target = target[:, self.shape_keys_parameters_index]
            shape_keys_loss = weights[4] * self.shape_keys_loss(shape_keys_target, shape_keys_prediction)

            loss += shape_keys_loss

            start = end
            end = start + len(self.scale_parameters_global_index)

            scale_global_prediction = prediction[:, start:end]
            scale_global_target = target[:, self.scale_parameters_global_index]
            scale_global_loss = weights[1] * self.scale_loss(scale_global_target, scale_global_prediction)

            loss += scale_global_loss

            start = end
            end = start + len(self.scale_parameters_index)

            scale_prediction = prediction[:, start:end]
            scale_target = target[:, self.scale_parameters_index]
            scale_loss = weights[5] * self.scale_loss(scale_target, scale_prediction)

            loss += scale_loss

            start = end
            end = start + len(self.rotation_parameters_global_index)//4 * 6

            rotation_global_prediction = prediction[:, start:end]
            rotation_global_target = target[:, self.rotation_parameters_global_index]

            if self.way_to_combine == "sum_divided_by_max_geol_squared":
                rotation_global_loss = weights[2] * ((self.rotation_loss(rotation_global_target, rotation_global_prediction))**2)
            else:
                rotation_global_loss = weights[2] * (self.rotation_loss(rotation_global_target, rotation_global_prediction))

            loss += rotation_global_loss

            start = end

            rotation_prediction = prediction[:, start:]
            rotation_target = target[:, self.rotation_parameters_index]

            if self.way_to_combine == "sum_divided_by_max_geol_squared":
                rotation_loss = weights[6] * ((self.rotation_loss(rotation_prediction, rotation_target))**2)
            else:
                rotation_loss = weights[6] * (self.rotation_loss(rotation_target, rotation_prediction))

            loss += rotation_loss

            return loss, location_loss, shape_keys_loss, scale_loss, rotation_loss, location_global_loss, scale_global_loss, rotation_global_loss
        
        elif self.parameters_to_estimate_type == "all_global":
            if self.way_to_combine != "GradNorm":
                weights = self.weights

            location_global_prediction = prediction[:, :len(self.location_parameters_global_index)]
            location_global_target = target[:, self.location_parameters_global_index]
            location_global_loss = weights[0] * self.location_loss(location_global_target, location_global_prediction)

            loss += location_global_loss

            scale_global_prediction = prediction[:,
                                len(self.location_parameters_global_index):len(self.location_parameters_global_index) + len(
                                    self.scale_parameters_global_index)]
            scale_global_target = target[:, self.scale_parameters_global_index]
            scale_global_loss = weights[1] * self.scale_loss(scale_global_target, scale_global_prediction)

            loss += scale_global_loss

            rotation_global_prediction = prediction[:,
                                    len(self.location_parameters_global_index) + len(self.scale_parameters_global_index):]
            rotation_global_target = target[:, self.rotation_parameters_global_index]

            if self.way_to_combine == "sum_divided_by_max_geol_squared":
                rotation_global_loss = weights[2] * ((self.rotation_loss(rotation_global_target, rotation_global_prediction))**2)
            else:
                rotation_global_loss = weights[2] * (self.rotation_loss(rotation_global_target, rotation_global_prediction))

            loss += rotation_global_loss

            return loss, torch.nan, torch.nan, torch.nan, torch.nan, location_global_loss, scale_global_loss, rotation_global_loss

        else:
            if self.way_to_combine != "GradNorm":
                weights = self.weights

            location_prediction = prediction[:, :len(self.location_parameters_index)]
            location_target = target[:, self.location_parameters_index]
            location_loss = weights[0] * self.location_loss(location_target, location_prediction)

            loss += location_loss

            shape_keys_prediction = prediction[:,
                                    len(self.location_parameters_index):len(self.location_parameters_index) + len(
                                        self.shape_keys_parameters_index)]
            shape_keys_target = target[:, self.shape_keys_parameters_index]
            shape_keys_loss = weights[1] * self.shape_keys_loss(shape_keys_target, shape_keys_prediction)

            loss += shape_keys_loss

            scale_prediction = prediction[:,
                                len(self.location_parameters_index) + len(self.shape_keys_parameters_index):len(
                                    self.location_parameters_index) + len(self.shape_keys_parameters_index) + len(
                                    self.scale_parameters_index)]
            scale_target = target[:, self.scale_parameters_index]
            scale_loss = weights[2] * self.scale_loss(scale_target, scale_prediction)

            loss += scale_loss

            rotation_prediction = prediction[:,
                                    len(self.location_parameters_index) + len(self.shape_keys_parameters_index) + len(
                                        self.scale_parameters_index):]
            rotation_target = target[:, self.rotation_parameters_index]

            if self.way_to_combine == "sum_divided_by_max_geol_squared":
                rotation_loss = weights[3] * ((self.rotation_loss(rotation_prediction, rotation_target))**2)
            else:
                rotation_loss = weights[3] * (self.rotation_loss(rotation_target, rotation_prediction))

            loss += rotation_loss

            return loss, location_loss, shape_keys_loss, scale_loss, rotation_loss, torch.nan, torch.nan, torch.nan
