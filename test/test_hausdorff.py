import numpy as np
from src.math_helpers import hausdorff_dist
import torch

pred = np.array([(1.0, 0.0, 3.0),
              (0.0, 1.0, 6.0),
              (-1.0, 0.0, 7.0),
              (0.0, -1.0, 9.0)])

test = np.array([(2.0, 0.0, 1.0),
              (0.0, 2.0, 1.0),
              (-2.0, 0.0, 5.0),
              (0.0, -4.0, 2.0)])

dist = hausdorff_dist(test, pred, htype='dir')
print(torch.from_numpy(dist))