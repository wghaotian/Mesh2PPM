import torch
import torch.nn as nn

class QuatGeoLoss(nn.Module):
    """Geodesic quaternion-based loss function adapted from
    S. Mahendran, H. Ali, and R. Vidal, 3D Pose Regression using 
    Convolutional Neural Networks. arXiv, 2017. 
    doi: 10.48550/ARXIV.1708.05628."""

    def __init__(self):     
        super(QuatGeoLoss, self).__init__()

    def forward(self, prediction, gr_truth):
        q_dot = torch.sum(gr_truth * prediction, dim=-1)
        loss = torch.mean( torch.arccos(abs(q_dot)) )

        return loss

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

        loss = torch.mean( torch.norm( gr_truth/gr_truth_norm.unsqueeze(1).repeat(1, 4) - prediction/prediction_norm.unsqueeze(1).repeat(1, 4), dim=1, p=2 ) )

        return loss