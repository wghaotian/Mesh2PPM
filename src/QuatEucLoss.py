import torch
import torch.nn as nn

class QuatEucLoss(nn.Module):
    def __init__(self):
        super(QuatEucLoss, self).__init__()

    def forward(self, prediction, gr_truth):
        prediction_norm = torch.norm(prediction, p=2, dim=1)      
        loss = torch.mean( torch.norm( gr_truth - prediction/prediction_norm.unsqueeze(1).repeat(1, 4), dim=1, p=2 ) )

        return loss