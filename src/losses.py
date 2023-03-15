r""" Loss functions for the PPM model."""
import torch

from src.math_helpers import angular_distance_of_normal_vectors_of_the_quaternions, quaternion_norm, gram_schmidt_mapping

class QuatGeoLoss(torch.nn.Module):
    r"""Geodesic quaternion-based loss function.

    S. Mahendran, H. Ali, and R. Vidal, 3D Pose Regression using
    Convolutional Neural Networks. arXiv, 2017.
    doi: 10.48550/ARXIV.1708.05628.
    
    Args:
        prediction (torch.Tensor): input tensor (model's prediction)
        gr_truth (torch.Tensor): target tensor (ground truth)

    Returns:
        torch.Tensor: loss
    """

    def forward(self, prediction, gr_truth):
        r""" Computes the geodesic loss between the predicted and ground truth.

        Args:
            prediction (torch.Tensor): input tensor (model's prediction)
            gr_truth (torch.Tensor): target tensor (ground truth)

        Returns:
            torch.Tensor: loss
        """
        q_dot = torch.sum(gr_truth*prediction, dim=-1)
        loss = torch.arccos(abs(q_dot))

        return torch.mean(loss)


class QuatEucLoss(torch.nn.Module):
    r"""Euclidian quaternion-based loss function.

    A. Kendall and R. Cipolla, “Geometric Loss Functions for Camera
    Pose Regression with Deep Learning,” in 2017 IEEE Conference on
    Computer Vision and Pattern Recognition (CVPR), 2017, pp. 6555–6564.
    doi: 10.1109/CVPR.2017.694.
    
    Args:
        prediction (torch.Tensor): input tensor (model's prediction)
        gr_truth (torch.Tensor): target tensor (ground truth)

    Returns:
        torch.Tensor: loss
    """

    def forward(self, prediction, gr_truth):
        r""" Computes the euclidian loss between the predicted and ground truth.

        Args:
            prediction (torch.Tensor): input tensor (model's prediction)
            gr_truth (torch.Tensor): target tensor (ground truth)

        Returns:
            torch.Tensor: loss
        """
        prediction_norm = torch.norm(prediction, p=2, dim=1)
        gr_truth_norm = torch.norm(gr_truth, p=2, dim=1)

        loss = torch.norm( gr_truth/gr_truth_norm.unsqueeze(1).repeat(1, 4) -\
             prediction/prediction_norm.unsqueeze(1).repeat(1, 4), dim=1, p=2 )

        return torch.mean(loss)

class QuatHyperLossPenalized(torch.nn.Module):
    r"""Quaternion-based hyper-sphere loss function.

    Args:
        prediction (torch.Tensor): input tensor (model's prediction)
        gr_truth (torch.Tensor): target tensor (ground truth)

    Returns:
        torch.Tensor: loss
    """

    def forward(self, prediction, gr_truth):
        r""" Computes the euclidian loss between the predicted and ground truth.

        Args:
            prediction (torch.Tensor): input tensor (model's prediction)
            gr_truth (torch.Tensor): target tensor (ground truth)

        Returns:
            torch.Tensor: loss
        """

        loss = angular_distance_of_normal_vectors_of_the_quaternions(torch.reshape(prediction,
            (prediction.shape[0],4,-1,)), torch.reshape(gr_truth, (gr_truth.shape[0],4,-1,)))

        # Penalize the loss if the predicted quaternion is not a unit quaternion
        prediction_norm = quaternion_norm(torch.reshape(prediction, (prediction.shape[0],4,-1,)))
        loss = loss + torch.abs(prediction_norm - 1)

        return torch.mean(loss)

class QuatHyperLoss(torch.nn.Module):
    r"""Quaternion-based hyper-sphere loss function.

    Karakottas et al., “360 Surface Regression with a Hyper-Sphere Loss,” Sep. 2019,
    https://arxiv.org/pdf/1909.07043.pdf; https://vcl3d.github.io/HyperSphereSurfaceRegression/

    Args:
        prediction  input tensor (model's prediction)
        gr_truth    target tensor (ground truth)

    Returns:
        Quaternion loss mean between target and input
        Quaternion loss map betweem target and input
    """

    def forward(self, prediction, gr_truth):
        r""" Computes the euclidian loss between the predicted and ground truth.

        Args:
            prediction (torch.Tensor): input tensor (model's prediction)
            gr_truth (torch.Tensor): target tensor (ground truth)

        Returns:
            torch.Tensor: loss
        """

        loss = angular_distance_of_normal_vectors_of_the_quaternions(torch.reshape(prediction,
            (prediction.shape[0],4,-1,)), torch.reshape(gr_truth, (gr_truth.shape[0],4,-1,)))

        return torch.mean(loss)


class BaseLoss(torch.nn.modules.Module):
    """ Base class for all losses. 
    
    Args:
        device (torch.device): device to use
        ppm_params_label (str): label of the PPM parameters
        geometric_loss_type (str): type of geometric loss
        quaternion_loss_type (str): type of quaternion loss
    """

    def __init__(self, device, ppm_params_label, geometric_loss_type, quaternion_loss_type):
        super().__init__()
        self.device = device

        self.train = False

        # Record the weights.
        self.num_losses = 4
        self.alphas = torch.zeros((self.num_losses,),
                        requires_grad=False).type(torch.FloatTensor).to(self.device)

        self.ppm_params_labels = ppm_params_label

        if geometric_loss_type == 'huber':
            self.geometric_loss = torch.nn.HuberLoss()
        elif geometric_loss_type == 'mse':
            self.geometric_loss = torch.nn.MSELoss()
        else:
            raise NotImplementedError(f'loss_fn_type {geometric_loss_type} is not implemented!')

        if quaternion_loss_type == 'quat_geo':
            self.quaternion_loss = QuatGeoLoss()
        elif quaternion_loss_type == 'quat_euc':
            self.quaternion_loss = QuatEucLoss()
        elif quaternion_loss_type == 'quat_hyper':
            self.quaternion_loss = QuatHyperLoss()
        elif quaternion_loss_type == 'quat_hyper_penalized':
            self.quaternion_loss = QuatHyperLossPenalized()
        else:
            raise NotImplementedError(f'loss_fn_type {quaternion_loss_type} is not implemented!')

    def to_eval(self):
        r""" Set the loss to evaluation mode. """
        self.train = False

    def to_train(self):
        r""" Set the loss to training mode. """
        self.train = True

    def forward(self, pred, target):
        r""" Computes the basic loss functions, without combining the components
            into the full objective yet. The loss wrappers take care of those.
            The predictions can either be a tuple of multi-scaled disps (as in Godard's MonoDepth)
            or a single disparity.
            According to our paper:
                'On the Benefit of Adversarial Learning for Monocular Depth Estimation'
            performance using a single full-scale disparity yields slightly better performance.

        Args:
            pred (torch.Tensor): input tensor (model's prediction)
            target (torch.Tensor): target tensor (ground truth)

        Returns:
            list: losses
        """
        location_idx = [i for i, s in enumerate(self.ppm_params_labels) if 'Location' in s]
        scale_idx = [i for i, s in enumerate(self.ppm_params_labels) if 'Scale' in s]
        shape_key_idx = [i for i, s in enumerate(self.ppm_params_labels) if 'Shape_key' in s]
        rotation_idx = [i for i, s in enumerate(self.ppm_params_labels) if 'Rotation' in s]

        location_loss = self.geometric_loss(pred[:, location_idx], target[:, location_idx])
        scale_loss = self.geometric_loss(pred[:, scale_idx], target[:, scale_idx])
        shape_key_loss = self.geometric_loss(pred[:, shape_key_idx], target[:, shape_key_idx])
        rotation_loss = self.quaternion_loss(pred[:, rotation_idx], target[:, rotation_idx])

        return [location_loss, scale_loss, shape_key_loss, rotation_loss]


class CoVWeightingLoss(BaseLoss):
    r"""Wrapper of the BaseLoss which weighs the losses to the Cov-Weighting method,
        where the statistics are maintained through Welford's algorithm. But now for 4 losses.

    Args:
        device (torch.device): device to use
        ppm_params_label (str): label of the PPM parameters
        geometric_loss_type (str): type of geometric loss
        quaternion_loss_type (str): type of quaternion loss
        mean_sort (str): how to compute the mean statistics: Full mean or decaying mean.
        mean_decay_param (float): decay parameter for the decaying mean.
    """

    def __init__(self,
        device,
        ppm_params_labels,
        geometric_loss_type,
        quaternion_loss_type,
        mean_sort,
        mean_decay_param):
        super().__init__(device, ppm_params_labels, geometric_loss_type, quaternion_loss_type)

        # How to compute the mean statistics: Full mean or decaying mean.
        self.mean_decay = True if mean_sort == 'decay' else False
        self.mean_decay_param = mean_decay_param

        self.current_iter = -1
        self.alphas = torch.zeros((self.num_losses,),
            requires_grad=False).type(torch.FloatTensor).to(self.device)

        # Initialize all running statistics at 0.
        self.running_mean_L = torch.zeros((self.num_losses,),
            requires_grad=False).type(torch.FloatTensor).to(
                self.device)
        self.running_mean_l = torch.zeros((self.num_losses,),
            requires_grad=False).type(torch.FloatTensor).to(
                self.device)
        self.running_S_l = torch.zeros((self.num_losses,),
            requires_grad=False).type(torch.FloatTensor).to(
                self.device)
        self.running_std_l = None

    def forward(self, pred, target, return_alphas=False):
        # Retrieve the unweighted losses.
        unweighted_losses = super(CoVWeightingLoss, self).forward(pred, target)
        # Put the losses in a list. Just for computing the weights.
        L = torch.tensor(unweighted_losses, requires_grad=False).to(self.device)

        # If we are doing validation, we would like to return an unweighted loss be able
        # to see if we do not overfit on the training set.
        linear_loss = torch.sum(L)
        if not self.train:
            return linear_loss

        # Increase the current iteration parameter.
        self.current_iter += 1
        # If we are at the zero-th iteration, set L0 to L. Else use the running mean.
        L0 = L.clone() if self.current_iter == 0 else self.running_mean_L
        # Compute the loss ratios for the current iteration given the current loss L.
        l = L / L0

        # If we are in the first iteration set alphas to all 1/32
        if self.current_iter <= 1:
            self.alphas = torch.ones((self.num_losses,),
                requires_grad=False).type(torch.FloatTensor).to(
                    self.device) / self.num_losses
        # Else, apply the loss weighting method.
        else:
            ls = self.running_std_l / self.running_mean_l
            self.alphas = ls / torch.sum(ls)

        # Apply Welford's algorithm to keep running means, variances of L,l.
        # But only do this throughout training the model.
        # 1. Compute the decay parameter the computing the mean.
        if self.current_iter == 0:
            mean_param = 0.0
        elif self.current_iter > 0 and self.mean_decay:
            mean_param = self.mean_decay_param
        else:
            mean_param = 1. - 1 / (self.current_iter + 1)

        # 2. Update the statistics for l
        x_l = l.clone().detach()
        new_mean_l = mean_param * self.running_mean_l + (1 - mean_param) * x_l
        self.running_S_l += (x_l - self.running_mean_l) * (x_l - new_mean_l)
        self.running_mean_l = new_mean_l

        # The variance is S / (t - 1), but we have current_iter = t - 1
        running_variance_l = self.running_S_l / (self.current_iter + 1)
        self.running_std_l = torch.sqrt(running_variance_l + 1e-8)

        # 3. Update the statistics for L
        x_L = L.clone().detach()
        self.running_mean_L = mean_param * self.running_mean_L + (1 - mean_param) * x_L

        # Get the weighted losses and perform a standard back-pass.
        weighted_losses = [self.alphas[i] * unweighted_losses[i]
                            for i in range(len(unweighted_losses))]
        loss = sum(weighted_losses)

        if return_alphas:
            return loss, self.alphas, linear_loss
        return loss


class LinearCombinedLoss(BaseLoss):
    r"""Linear combination of the losses.

    Args:
        device (torch.device): device to use
        ppm_params_label (str): label of the PPM parameters
        geometric_loss_type (str): type of geometric loss
        quaternion_loss_type (str): type of quaternion loss
    """

    def __init__(self, device, ppm_params_labels, geometric_loss_type, quaternion_loss_type):
        super().__init__(device,
            ppm_params_labels,
            geometric_loss_type,
            quaternion_loss_type)


        location_idx = [i for i, s in enumerate(ppm_params_labels) if 'Location' in s]
        scale_idx = [i for i, s in enumerate(ppm_params_labels) if 'Scale' in s]
        shape_key_idx = [i for i, s in enumerate(ppm_params_labels) if 'Shape_key' in s]
        rotation_idx = [i for i, s in enumerate(ppm_params_labels) if 'Rotation' in s]

        self.losses = []

        if len(location_idx) > 0:
            loss = {}
            loss['idx'] = location_idx
            if geometric_loss_type == 'huber':
                loss['loss'] = torch.nn.HuberLoss()
            elif geometric_loss_type == 'mse':
                loss['loss'] = torch.nn.MSELoss()
            else:
                raise NotImplementedError(f'loss_fn_type {geometric_loss_type} is not implemented!')
            self.losses.append(loss)

        if len(scale_idx) > 0:
            loss = {}
            loss['idx'] = scale_idx
            if geometric_loss_type == 'huber':
                loss['loss'] = torch.nn.HuberLoss()
            elif geometric_loss_type == 'mse':
                loss['loss'] = torch.nn.MSELoss()
            else:
                raise NotImplementedError(f'loss_fn_type {geometric_loss_type} is not implemented!')
            self.losses.append(loss)

        if len(shape_key_idx) > 0:
            loss = {}
            loss['idx'] = shape_key_idx
            if geometric_loss_type == 'huber':
                loss['loss'] = torch.nn.HuberLoss()
            elif geometric_loss_type == 'mse':
                loss['loss'] = torch.nn.MSELoss()
            else:
                raise NotImplementedError(f'loss_fn_type {geometric_loss_type} is not implemented!')
            self.losses.append(loss)

        if len(rotation_idx) > 0:
            loss = {}
            loss['idx'] = rotation_idx
            if quaternion_loss_type == 'quat_geo':
                loss['loss'] = QuatGeoLoss()
            elif quaternion_loss_type == 'quat_euc':
                loss['loss'] = QuatEucLoss()
            elif quaternion_loss_type == 'quat_hyper':
                loss['loss'] = QuatHyperLoss()
            elif quaternion_loss_type == 'quat_hyper_penalized':
                loss['loss'] = QuatHyperLossPenalized()
            else:
                raise NotImplementedError(f'loss_fn_type {quaternion_loss_type} is not implemented!')
            self.losses.append(loss)

    def forward(self, pred, target):
        return sum([loss['loss'](pred[:, loss['idx']], target[:, loss['idx']]) for loss in self.losses])
    

class GeodesicLoss6D(torch.nn.Module):
    def __init__(self, device, ppm_params_labels, geometric_loss_type, eps=1e-7):
        super().__init__()

        self.device = device

        self.ppm_params_labels = ppm_params_labels
        location_idx = [i for i, s in enumerate(ppm_params_labels) if 'Location' in s]
        scale_idx = [i for i, s in enumerate(ppm_params_labels) if 'Scale' in s]
        shape_key_idx = [i for i, s in enumerate(ppm_params_labels) if 'Shape_key' in s]
        self.rotation_idx = [i for i, s in enumerate(ppm_params_labels) if 'Rotation' in s]

        ppm_params_labels_without_rotation = [label for label in ppm_params_labels if 'Rotation' not in label]
        location_idx_without_rotation = [i for i, s in enumerate(ppm_params_labels_without_rotation) if 'Location' in s]
        scale_idx_without_rotation = [i for i, s in enumerate(ppm_params_labels_without_rotation) if 'Scale' in s]
        shape_key_idx_without_rotation = [i for i, s in enumerate(ppm_params_labels_without_rotation) if 'Shape_key' in s]
        
        self.losses = []

        if len(location_idx) > 0:
            loss = {}
            loss['idx'] = location_idx
            loss['idx_without_rotation'] = location_idx_without_rotation
            if geometric_loss_type == 'huber':
                loss['loss'] = torch.nn.HuberLoss()
            elif geometric_loss_type == 'mse':
                loss['loss'] = torch.nn.MSELoss()
            else:
                raise NotImplementedError(f'loss_fn_type {geometric_loss_type} is not implemented!')
            self.losses.append(loss)

        if len(scale_idx) > 0:
            loss = {}
            loss['idx'] = scale_idx
            loss['idx_without_rotation'] = scale_idx_without_rotation
            if geometric_loss_type == 'huber':
                loss['loss'] = torch.nn.HuberLoss()
            elif geometric_loss_type == 'mse':
                loss['loss'] = torch.nn.MSELoss()
            else:
                raise NotImplementedError(f'loss_fn_type {geometric_loss_type} is not implemented!')
            self.losses.append(loss)

        if len(shape_key_idx) > 0:
            loss = {}
            loss['idx'] = shape_key_idx
            loss['idx_without_rotation'] = shape_key_idx_without_rotation
            if geometric_loss_type == 'huber':
                loss['loss'] = torch.nn.HuberLoss()
            elif geometric_loss_type == 'mse':
                loss['loss'] = torch.nn.MSELoss()
            else:
                raise NotImplementedError(f'loss_fn_type {geometric_loss_type} is not implemented!')
            self.losses.append(loss)
        self.eps = eps

    def forward(self, pred, target):

        target = target.to(self.device)

        target_rot_mat = gram_schmidt_mapping(torch.reshape(target[:, self.rotation_idx], (target[:, self.rotation_idx].shape[0],-1,4,)))
        pred_rot_mat = torch.reshape(pred[:, len(self.ppm_params_labels)-len(self.rotation_idx):], (pred[:, len(self.ppm_params_labels)-len(self.rotation_idx):].shape[0],-1,3,2))
        pred_rot_mat = torch.cat((pred_rot_mat, torch.linalg.cross(pred_rot_mat[...,0], pred_rot_mat[...,1]).unsqueeze(-1).to(pred_rot_mat.device)), dim=3)

        m = torch.einsum('bijk,bijk->bikj', pred_rot_mat, target_rot_mat)

        cos = (  m[...,0,0] + m[...,1,1] + m[...,2,2] - 1 )/2        
        theta = torch.acos(torch.clamp(cos, -1+self.eps, 1-self.eps))

        loss = torch.mean(theta) / torch.pi

        if len(self.losses) > 1:
            loss += sum([loss['loss'](pred[:, loss['idx_without_rotation']], target[:, loss['idx']]) for loss in self.losses])

        return loss