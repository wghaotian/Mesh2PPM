from scipy.spatial.distance import directed_hausdorff
import numpy as np
import math
import torch

def hausdorff_dist(prediction, target, htype='dir', device='cpu'):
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

    if htype == 'dir':
        dist = np.asarray(directed_hausdorff(prediction, target)[0], dtype=np.float32)
    elif htype == 'gen':
        dist = np.asarray(max(directed_hausdorff(prediction, target)[0], directed_hausdorff(target, prediction)[0]), dtype=np.float32)
    elif htype == 'point_old':
        if type(prediction) is not torch.Tensor:
            prediction = torch.from_numpy(prediction)
        if type(target) is not torch.Tensor:
            target = torch.from_numpy(target)
        dist = []
        for idx_pred in range(len(prediction)):
            dist_min = math.inf        
            for idx_targ in range(len(target)):
                dist_point = torch.linalg.norm(prediction[idx_pred]-target[idx_targ])
                dist_min = min(dist_min, dist_point)
                    
            dist.append(dist_min)
        dist = torch.Tensor(dist)
    elif htype == 'point':
        if type(prediction) is not torch.Tensor:
            prediction = torch.from_numpy(prediction)
        if type(target) is not torch.Tensor:
            target = torch.from_numpy(target)
        dist = torch.zeros(prediction.shape[0], dtype=torch.float32)
        for idx_pred in range(dist.shape[0]):
            dist_min = torch.linalg.norm(prediction[idx_pred].to(device)-target.to(device), axis=1)
            dist[idx_pred] = torch.min(dist_min)
    else:
        raise NotImplementedError('htype %s is not implemented!' % htype)

    return dist

def angular_distance_of_normal_vectors_of_the_quaternions(prediction, gr_truth):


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
    angles = torch.atan2(vec_diff, real_diff)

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

    print('point-wise directed Hausdorff distance (vectorized) == point-wise directed Hausdorff distance: %s' % torch.all(dist_point == dist_point_vectorized))