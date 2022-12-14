from scipy.spatial.distance import directed_hausdorff
import numpy as np
import math

def hausdorff_dist(prediction, target, htype='dir'):
    """
    <prediction>: numpy array of the predicted point cloud in Cartesian coordinates XYZ
    <target>: numpy array of the target point cloud in Cartesian coordinates XYZ
    <htype>: Type of the Hausdorff distance to be calculated. Can be any of
        'dir': directed Hausdorff distance (change order of prediction and target if required)
        'gen': general Hausdorff distance (maximum of both directed Hausdorff distances)
        'point': point-wise directed Hausdorff distance (change order of prediction and target if required)
    
    A. A. Taha and A. Hanbury, “An efficient algorithm for calculating the exact Hausdorff distance.” 
    IEEE Transactions On Pattern Analysis And Machine Intelligence, vol. 37 pp. 2153-63, 2015."""

    if np.all(prediction == target):
        return np.asarray(0.0, dtype=np.float32)

    match htype: 
        case 'dir':
            dist = np.asarray(directed_hausdorff(prediction, target)[0], dtype=np.float32)
        case 'gen':
            dist = np.asarray(max(directed_hausdorff(prediction, target)[0], directed_hausdorff(target, prediction)[0]), dtype=np.float32)
        case 'point':
            dist = []
            for idx_pred in range(len(prediction)):
                dist_min = math.inf        
                for idx_targ in range(len(target)):
                    dist_point = np.linalg.norm(prediction[idx_pred]-target[idx_targ])
                    dist_min = min(dist_min, dist_point)
                        
                dist.append(dist_min)
            dist = np.asarray(dist, dtype=np.float32)
        case other:
            raise NotImplementedError('htype %s is not implemented!' % htype)

    return dist