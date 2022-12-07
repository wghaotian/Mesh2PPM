import torch
import torch.nn as nn

class QuatGeoLoss(nn.Module):
    def __init__(self):     
        super(QuatGeoLoss, self).__init__()

    def forward(self, prediction, gr_truth):
        q_dot = torch.sum(gr_truth * prediction, dim=-1)
        loss = torch.mean( torch.arccos(abs(q_dot)) )

        return loss



