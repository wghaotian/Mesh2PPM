import torch
import torch.nn as nn
import math

class QuatGeoLoss(nn.Module):
    """Geodesic quaternion-based loss function adapted from
    S. Mahendran, H. Ali, and R. Vidal, 3D Pose Regression using 
    Convolutional Neural Networks. arXiv, 2017. 
    doi: 10.48550/ARXIV.1708.05628."""

    def __init__(self):     
        super(QuatGeoLoss, self).__init__()

    def forward(self, prediction, gr_truth):
        q_dot = torch.sum(gr_truth * prediction, dim=-1)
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
        input       input tensor (model's prediction)
        target      target tensor (ground truth)
        use_mask    set True to compute masked loss
        mask        Binary mask tensor
    \return
        Quaternion loss mean between target and input
        Quaternion loss map betweem target and input
    """

    def __init__(self):
        super(QuatHyperLoss, self).__init__()

    def forward(self, prediction, gr_truth, use_mask = True, mask = None):
       
        # calculate cross product
        q_pred = -prediction
        loss_x = gr_truth[:, 1] * q_pred[:, 2] - gr_truth[:, 2] * q_pred[:, 1]
        loss_y = gr_truth[:, 2] * q_pred[:, 0] - gr_truth[:, 0] * q_pred[:, 2]
        loss_z = gr_truth[:, 0] * q_pred[:, 1] - gr_truth[:, 1] * q_pred[:, 0]
        loss_re = -gr_truth[:, 0] * q_pred[:, 0] - gr_truth[:, 1] * q_pred[:, 1] - gr_truth[:, 2] * q_pred[:, 2]

        loss_x = loss_x.unsqueeze(1)
        loss_y = loss_y.unsqueeze(1)
        loss_z = loss_z.unsqueeze(1)
        # loss_xyz = torch.cat((loss_x, loss_y, loss_z), 1)
        
        # calculate dot product
        dot = loss_x * loss_x + loss_y * loss_y + loss_z * loss_z
        eps = torch.ones_like(dot) * 1e-8

        vec_diff = torch.sqrt(torch.max(dot, eps))
        real_diff = torch.sign(loss_re) * torch.abs(loss_re)
        real_diff = real_diff.unsqueeze(1)
        
        loss = torch.atan2(vec_diff, real_diff) / (torch.tensor(math.pi))

        if mask is not None:
            count = torch.sum(mask)
            mask = mask[:, 0, :, :].unsqueeze(1)
            masked_loss = loss * mask
            return torch.sum(masked_loss) / count, masked_loss

        return torch.mean(loss)

# class QuatSmoothLoss(nn.Module):
#     '''
#     Smoothness loss
#     \param
#         input   input tensor (model's prediction)
#     '''
#     def __init__(self):
#         super(QuatSmoothLoss, self).__init__()

#     def forward(input, use_mask = True, mask = None):
#         grads_x = grad_x(input)
#         grads_y = grad_y(input)
#         loss = torch.abs(grads_x) + torch.abs(grads_y)
#         if mask is not None:
#             count = torch.sum(mask).item()
#             masked_loss = mask * loss
#             return torch.sum(masked_loss) / count, masked_loss
#         return torch.mean(loss), loss