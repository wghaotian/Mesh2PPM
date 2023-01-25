import torch
import torch.nn as nn
from pandas import read_csv

from src.math_helpers import angular_distance_of_normal_vectors_of_the_quaternions

class QuatGeoLoss(nn.Module):
    """Geodesic quaternion-based loss function adapted from
    S. Mahendran, H. Ali, and R. Vidal, 3D Pose Regression using
    Convolutional Neural Networks. arXiv, 2017.
    doi: 10.48550/ARXIV.1708.05628."""

    def __init__(self):
        super(QuatGeoLoss, self).__init__()

    def forward(self, prediction, gr_truth):
        q_dot = torch.sum(gr_truth*prediction, dim=-1)
        loss = torch.arccos(abs(q_dot))

        return torch.mean(loss)


class QuatEucLoss(nn.Module):
    """Euclidian quaternion-based loss function adapted from
    A. Kendall and R. Cipolla, “Geometric Loss Functions for Camera
    Pose Regression with Deep Learning,” in 2017 IEEE Conference on
    Computer Vision and Pattern Recognition (CVPR), 2017, pp. 6555–6564.
    doi: 10.1109/CVPR.2017.694."""

    def __init__(self):
        super(QuatEucLoss, self).__init__()

    def forward(self, prediction, gr_truth):
        prediction_norm = torch.norm(prediction, p=2, dim=1)
        gr_truth_norm = torch.norm(gr_truth, p=2, dim=1)

        loss = torch.norm( gr_truth/gr_truth_norm.unsqueeze(1).repeat(1, 4) - prediction/prediction_norm.unsqueeze(1).repeat(1, 4), dim=1, p=2 )

        return torch.mean(loss)


class QuatHyperLoss(nn.Module):
    """
    Quaternion-based hyper-sphere loss function adapted from
    Karakottas et al., “360 Surface Regression with a Hyper-Sphere Loss,” Sep. 2019,
    https://arxiv.org/pdf/1909.07043.pdf; https://vcl3d.github.io/HyperSphereSurfaceRegression/

    \param
        prediction  input tensor (model's prediction)
        gr_truth    target tensor (ground truth)

    \return
        Quaternion loss mean between target and input
        Quaternion loss map betweem target and input
    """

    def __init__(self):
        super(QuatHyperLoss, self).__init__()

    def forward(self, prediction, gr_truth):

        # Multiply rotation angles by factor 2 because the original implementation considers q = cos(Theta) + j*sin(Theta) + k*sin(Theta) + l*sin(Theta);
        # Apply clamping using eps_acos because torch.acos() and torch.asin() cause a diverging gradient for arguments of -1 and 1 
        eps_acos = torch.finfo(torch.float32).eps
        prediction[:, 0, :] = torch.cos(torch.acos(torch.clamp(prediction[:, 0, :].clone(), -1+eps_acos, 1-eps_acos))*2)
        prediction[:, 1:4, :] = torch.sin(torch.asin(torch.clamp(prediction[:, 1:4, :].clone(), -1+eps_acos, 1-eps_acos))*2)

        gr_truth[:, 0, :] = torch.cos(torch.acos(torch.clamp(gr_truth[:, 0, :].clone(), -1+eps_acos, 1-eps_acos))*2)
        gr_truth[:, 1:4, :] = torch.sin(torch.asin(torch.clamp(gr_truth[:, 1:4, :].clone(), -1+eps_acos, 1-eps_acos))*2)

        # Normalize quaternions
        prediction_norm = torch.norm(prediction, p=2, dim=1)
        prediction = prediction / prediction_norm.unsqueeze(1).repeat(1, 4, 1)

        gr_truth_norm = torch.norm(gr_truth, p=2, dim=1)
        gr_truth = gr_truth / gr_truth_norm.unsqueeze(1).repeat(1, 4, 1)

        # Calculate dot product
        q_pred = -prediction
        loss_re = -gr_truth[:,0,:]*q_pred[:,0,:] - gr_truth[:,1,:]*q_pred[:,1,:] - gr_truth[:,2,:]*q_pred[:,2,:] - gr_truth[:,3,:]*q_pred[:,3,:]

        # Calculate cross product
        loss_x = gr_truth[:, 0, :]*q_pred[:, 1, :] + q_pred[:, 0, :]*gr_truth[:, 1, :] + gr_truth[:, 2, :]*q_pred[:, 3, :] - gr_truth[:, 3, :]*q_pred[:, 2, :]
        loss_y = gr_truth[:, 0, :]*q_pred[:, 2, :] + q_pred[:, 0, :]*gr_truth[:, 2, :] + gr_truth[:, 3, :]*q_pred[:, 1, :] - gr_truth[:, 1, :]*q_pred[:, 3, :]
        loss_z = gr_truth[:, 0, :]*q_pred[:, 3, :] + q_pred[:, 0, :]*gr_truth[:, 3, :] + gr_truth[:, 1, :]*q_pred[:, 2, :] - gr_truth[:, 2, :]*q_pred[:, 1, :]

        loss_x = loss_x.unsqueeze(1)
        loss_y = loss_y.unsqueeze(1)
        loss_z = loss_z.unsqueeze(1)

        dot = loss_x*loss_x + loss_y*loss_y + loss_z*loss_z
        # eps = torch.ones_like(dot)*1e-10

        # vec_diff = torch.sqrt(torch.max(dot, eps))
        vec_diff = torch.sqrt(dot)
        real_diff = loss_re.unsqueeze(1)

        # loss = torch.atan2(vec_diff, real_diff) / (torch.tensor(math.pi))
        loss = torch.atan2(vec_diff, real_diff)

        return torch.mean(loss)


class BaseLoss(nn.modules.Module):

    def __init__(self, device, ppm_params_label, geometric_loss_type, quaternion_loss_type):
        super(BaseLoss, self).__init__()
        self.device = device

        self.n = 4
        self.train = False

        # Record the weights.
        self.num_losses = 4
        self.alphas = torch.zeros((self.num_losses,), requires_grad=False).type(torch.FloatTensor).to(self.device)


        csv_data = read_csv('./resources/PPM_params_default_v1.csv', header=None)
        self.ppm_params_labels = ppm_params_label

        if geometric_loss_type == 'huber':
            self.geometric_loss = nn.HuberLoss()
        elif geometric_loss_type == 'mse':
            self.geometric_loss = nn.MSELoss()
        else:
            raise NotImplementedError('loss_fn_type %s is not implemented!' % geometric_loss_type)

        if quaternion_loss_type == 'quat_geo':
            self.quaternion_loss = QuatGeoLoss()
        elif quaternion_loss_type == 'quat_euc':
            self.quaternion_loss = QuatEucLoss()
        elif quaternion_loss_type == 'quat_hyper':
            self.quaternion_loss = QuatHyperLoss()
        else:
            raise NotImplementedError('loss_fn_type %s is not implemented!' % quaternion_loss_type)

    def to_eval(self):
        self.train = False

    def to_train(self):
        self.train = True

    def forward(self, pred, target):
        """ Computes the basic loss functions, without combining the components
            into the full objective yet. The loss wrappers take care of those.
            The predictions can either be a tuple of multi-scaled disps (as in Godard's MonoDepth)
            or a single disparity.
            According to our paper 'On the Benefit of Adversarial Learning for Monocular Depth Estimation'
            performance using a single full-scale disparity yields slightly better performance.
        Args:
            pred    [disp1, disp2, disp3, disp4] OR disp
            target  [left, right]
        Return:
            (float): The loss
        """
        location_idx = [i for i, s in enumerate(self.ppm_params_labels) if 'Location' in s]
        scale_idx = [i for i, s in enumerate(self.ppm_params_labels) if 'Scale' in s]
        shape_key_idx = [i for i, s in enumerate(self.ppm_params_labels) if 'Shape_key' in s]
        rotation_idx = [i for i, s in enumerate(self.ppm_params_labels) if 'Rotation' in s]

        location_loss = self.geometric_loss(pred[:, location_idx], target[:, location_idx])
        scale_loss = self.geometric_loss(pred[:, scale_idx], target[:, scale_idx])
        shape_key_loss = self.geometric_loss(pred[:, shape_key_idx], target[:, shape_key_idx])
        rotation_loss = self.quaternion_loss(torch.reshape(pred[:, rotation_idx], (pred.shape[0],4,-1,)), torch.reshape(target[:, rotation_idx], (target.shape[0],4,-1,)))

        return [location_loss, scale_loss, shape_key_loss, rotation_loss]


class CoVWeightingLoss(BaseLoss):

    """
        Wrapper of the BaseLoss which weighs the losses to the Cov-Weighting method,
        where the statistics are maintained through Welford's algorithm. But now for 32 losses.
    """

    def __init__(self, device, ppm_params_labels, geometric_loss_type, quaternion_loss_type, mean_sort, mean_decay_param):
        super(CoVWeightingLoss, self).__init__(device, ppm_params_labels, geometric_loss_type, quaternion_loss_type)

        # How to compute the mean statistics: Full mean or decaying mean.
        self.mean_decay = True if mean_sort == 'decay' else False
        self.mean_decay_param = mean_decay_param

        self.current_iter = -1
        self.alphas = torch.zeros((self.num_losses,), requires_grad=False).type(torch.FloatTensor).to(self.device)

        # Initialize all running statistics at 0.
        self.running_mean_L = torch.zeros((self.num_losses,), requires_grad=False).type(torch.FloatTensor).to(
            self.device)
        self.running_mean_l = torch.zeros((self.num_losses,), requires_grad=False).type(torch.FloatTensor).to(
            self.device)
        self.running_S_l = torch.zeros((self.num_losses,), requires_grad=False).type(torch.FloatTensor).to(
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
            self.alphas = torch.ones((self.num_losses,), requires_grad=False).type(torch.FloatTensor).to(
                self.device) / self.num_losses
        # Else, apply the loss weighting method.
        else:
            ls = self.running_std_l / self.running_mean_l
            self.alphas = ls / torch.sum(ls)

        # Apply Welford's algorithm to keep running means, variances of L,l. But only do this throughout
        # training the model.
        # 1. Compute the decay parameter the computing the mean.
        if self.current_iter == 0:
            mean_param = 0.0
        elif self.current_iter > 0 and self.mean_decay:
            mean_param = self.mean_decay_param
        else:
            mean_param = (1. - 1 / (self.current_iter + 1))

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
        weighted_losses = [self.alphas[i] * unweighted_losses[i] for i in range(len(unweighted_losses))]
        loss = sum(weighted_losses)

        if return_alphas:
            return loss, self.alphas, linear_loss
        return loss


class Loss(nn.Module):

    def __init__(self, estimate_global_params, geometric_loss_type, quaternion_loss_type):
        super(Loss, self).__init__()

        csv_data = read_csv('./resources/PPM_params_default_v1.csv', header=None)
        if estimate_global_params:
            self.ppm_params_labels = list(csv_data.iloc[:,0].values)
        else:
            self.ppm_params_labels = list(csv_data.iloc[:,0].values)[10:]

        if geometric_loss_type == 'huber':
            self.geometric_loss = nn.HuberLoss()
        elif geometric_loss_type == 'mse':
            self.geometric_loss = nn.MSELoss()
        else:
            raise NotImplementedError('loss_fn_type %s is not implemented!' % geometric_loss_type)

        if quaternion_loss_type == 'quat_geo':
            self.quaternion_loss = QuatGeoLoss()
        elif quaternion_loss_type == 'quat_euc':
            self.quaternion_loss = QuatEucLoss()
        elif quaternion_loss_type == 'quat_hyper':
            self.quaternion_loss = QuatHyperLoss()
        else:
            raise NotImplementedError('loss_fn_type %s is not implemented!' % quaternion_loss_type)

    def forward(self, pred, target) -> float:
        """Calculate the loss.

        Args:
        -----
            prediction (torch.Tensor): Prediction tensor.
            gr_truth (torch.Tensor): Ground truth tensor.

        Returns:
        --------
            float: Loss value.
        """
        location_idx = [i for i, s in enumerate(self.ppm_params_labels) if 'Location' in s]
        scale_idx = [i for i, s in enumerate(self.ppm_params_labels) if 'Scale' in s]
        shape_key_idx = [i for i, s in enumerate(self.ppm_params_labels) if 'Shape_key' in s]
        rotation_idx = [i for i, s in enumerate(self.ppm_params_labels) if 'Rotation' in s]

        location_loss = self.geometric_loss(pred[:, location_idx], target[:, location_idx])
        scale_loss = self.geometric_loss(pred[:, scale_idx], target[:, scale_idx])
        shape_key_loss = self.geometric_loss(pred[:, shape_key_idx], target[:, shape_key_idx])
        rotation_loss = self.quaternion_loss(torch.reshape(pred[:, rotation_idx], (pred.shape[0],4,-1,)), torch.reshape(target[:, rotation_idx], (target.shape[0],4,-1,)))

        loss = location_loss + scale_loss + shape_key_loss + rotation_loss

        return loss
