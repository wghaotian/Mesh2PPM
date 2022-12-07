import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import roma

class QuatGeoLoss(nn.Module):
    def __init__(self):
        super(QuatGeoLoss, self).__init__()

    def forward(self, prediction, gr_truth):
        
        # Change quaternion order from W,X,Y,Z to X,Y,Z,W (RoMa convention)
        cidx = torch.LongTensor([3,0,1,2])
        q_pred = prediction.clone().detach()
        q_pred[:,cidx] = prediction

        q_gr_truth = gr_truth.clone().detach()
        q_gr_truth[:,cidx] = gr_truth

        q_dot = torch.sum(q_gr_truth * q_pred, dim=-1)

        loss = torch.mean( torch.arccos(abs(q_dot)) )

        return loss



