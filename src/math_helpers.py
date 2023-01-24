from scipy.spatial.distance import directed_hausdorff
import numpy as np
import math
import torch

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
        case 'point_old':
            dist = []
            for idx_pred in range(len(prediction)):
                dist_min = math.inf        
                for idx_targ in range(len(target)):
                    dist_point = np.linalg.norm(prediction[idx_pred]-target[idx_targ])
                    dist_min = min(dist_min, dist_point)
                        
                dist.append(dist_min)
            dist = np.asarray(dist, dtype=np.float32)
        case 'point':
            dist = []
            for idx_pred in range(len(prediction)):
                dist_min = np.linalg.norm(prediction[idx_pred]-target, axis=1)
                dist.append(np.min(dist_min))
            dist = np.asarray(dist, dtype=np.float32)
        case other:
            raise NotImplementedError('htype %s is not implemented!' % htype)

    return dist

def angular_distance_of_normal_vectors_of_the_quaternions(first_quaternion, second_quaternion):

    # normalize quaternions
    first_quaternion_norm = torch.norm(first_quaternion, p=2, dim=1)
    first_quaternion = first_quaternion / first_quaternion_norm.unsqueeze(1).repeat(1, 4, 1)

    second_quaternion_norm = torch.norm(second_quaternion, p=2, dim=1)
    second_quaternion = second_quaternion / second_quaternion_norm.unsqueeze(1).repeat(1, 4, 1)

    first_quaternion = -first_quaternion

    loss_re = second_quaternion[:,0,:]*first_quaternion[:,0,:] - second_quaternion[:,1,:]*first_quaternion[:,1,:] - second_quaternion[:,2,:]*first_quaternion[:,2,:] - second_quaternion[:,3,:]*first_quaternion[:,3,:]


    loss_x = second_quaternion[:, 0, :]*first_quaternion[:, 1, :] + first_quaternion[:, 0, :]*second_quaternion[:, 1, :] + second_quaternion[:, 2, :]*second_quaternion[:, 3, :] - second_quaternion[:, 3, :]*first_quaternion[:, 2, :]
    loss_y = second_quaternion[:, 0, :]*first_quaternion[:, 2, :] + first_quaternion[:, 0, :]*second_quaternion[:, 2, :] + second_quaternion[:, 3, :]*first_quaternion[:, 1, :] - second_quaternion[:, 1, :]*first_quaternion[:, 3, :]
    loss_z = second_quaternion[:, 0, :]*first_quaternion[:, 3, :] + first_quaternion[:, 0, :]*second_quaternion[:, 3, :] + second_quaternion[:, 1, :]*first_quaternion[:, 2, :] - second_quaternion[:, 2, :]*first_quaternion[:, 1, :]

    loss_x = loss_x.unsqueeze(1)
    loss_y = loss_y.unsqueeze(1)
    loss_z = loss_z.unsqueeze(1)

    dot = loss_x*loss_x + loss_y*loss_y + loss_z*loss_z
    eps = torch.ones_like(dot)*1e-8

    vec_diff = torch.sqrt(torch.max(dot, eps))
    real_diff = loss_re.unsqueeze(1)

    angles = torch.atan2(vec_diff, real_diff) / (torch.tensor(math.pi))

    return angles

if __name__ == '__main__':
    import random

    # generate random point clouds
    num_points = 1000
    prediction = np.asarray([[random.random(), random.random(), random.random()] for i in range(num_points)], dtype=np.float32)
    target = np.asarray([[random.random(), random.random(), random.random()] for i in range(num_points)], dtype=np.float32)

    # calculate Hausdorff distances
    import time
    start = time.time()
    dist_point = hausdorff_dist(prediction, target, htype='point_old')
    end = time.time()
    print('point-wise directed Hausdorff distance time: %f' % (end - start))

    start = time.time()
    dist_point_vectorized = hausdorff_dist(prediction, target, htype='point')
    end = time.time()
    print('point-wise directed Hausdorff distance (vectorized) time: %f' % (end - start))

    print('point-wise directed Hausdorff distance (vectorized) == point-wise directed Hausdorff distance: %s' % np.all(dist_point == dist_point_vectorized))