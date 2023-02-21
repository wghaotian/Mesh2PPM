from scipy.spatial.distance import directed_hausdorff
import numpy as np
import torch

def hausdorff_dist(prediction: torch.Tensor, target: torch.Tensor, htype: str='dir', device: str='cpu') -> torch.Tensor:
    r""" Calculates the Hausdorff distance between two point clouds.
    
    A. A. Taha and A. Hanbury, 
    “An efficient algorithm for calculating the exact Hausdorff distance.” 
    IEEE Transactions On Pattern Analysis And Machine Intelligence, vol. 37 pp. 2153-63, 2015.

    Args:
        prediction (np.array): redicted point cloud in Cartesian coordinates XYZ
        target (np.array): target point cloud in Cartesian coordinates XYZ
        htpe (str): Type of the Hausdorff distance to be calculated.
            Can be 'gen' for general (maximum of both directed Hausdorff distances),
            'point' for point-to-point (change order of prediction and target if required)
            or 'point' for point-wise directed Hausdorff distance
            (change order of prediction and target if required).
        device (str): Device on which the tensors are stored.

    Returns:
        dist (np.array): Hausdorff distance between the two point clouds
    
    """

    if np.all(prediction == target):
        return np.asarray(0.0, dtype=np.float32)

    if htype == 'dir':
        dist = np.asarray(directed_hausdorff(prediction, target)[0], dtype=np.float32)
    elif htype == 'gen':
        dist = np.asarray(max(directed_hausdorff(prediction, target)[0],
                            directed_hausdorff(target, prediction)[0]), dtype=np.float32)
    elif htype == 'point':
        if isinstance(prediction, np.ndarray):
            prediction = torch.from_numpy(prediction)
        if isinstance(target, np.ndarray):
            target = torch.from_numpy(target)

        dist = torch.zeros(prediction.shape[0], dtype=torch.float32)
        for idx_pred in range(dist.shape[0]):
            dist_min = torch.linalg.norm(prediction[idx_pred].to(device)-target.to(device), axis=1)
            dist[idx_pred] = torch.min(dist_min)
    else:
        raise NotImplementedError(f'htype {htype} is not implemented!')

    return dist


def angular_distance_of_normal_vectors_of_the_quaternions(prediction: torch.Tensor,
                                                          gr_truth: torch.Tensor) -> float:
    r""" Calculates the angular distance between the normal vectors of the quaternions.

    Args:
        prediction (torch.Tensor): predicted quaternions
        gr_truth (torch.Tensor): ground truth quaternions

    Returns:
        angles (torch.Tensor): angular distance between the normal vectors of the quaternions

    """

    conj_pred = prediction
    conj_pred[:,1:4,:] = -prediction[:,1:4,:]

    prediction_norm_squared = torch.norm(prediction, p=2, dim=1)**2
    inv_pred = conj_pred / prediction_norm_squared.unsqueeze(1).repeat(1, 4, 1)

    loss_re = gr_truth[:,0,:]*inv_pred[:,0,:] - \
              gr_truth[:,1,:]*inv_pred[:,1,:] - \
              gr_truth[:,2,:]*inv_pred[:,2,:] - \
              gr_truth[:,3,:]*inv_pred[:,3,:]

    loss_x = gr_truth[:, 0, :]*inv_pred[:, 1, :] + \
             gr_truth[:, 1, :]*inv_pred[:, 0, :] + \
             gr_truth[:, 2, :]*inv_pred[:, 3, :] - \
             gr_truth[:, 3, :]*inv_pred[:, 2, :]
    
    loss_y = gr_truth[:, 0, :]*inv_pred[:, 2, :] + \
             gr_truth[:, 2, :]*inv_pred[:, 0, :] + \
             gr_truth[:, 3, :]*inv_pred[:, 1, :] - \
             gr_truth[:, 1, :]*inv_pred[:, 3, :]

    loss_z = gr_truth[:, 0, :]*inv_pred[:, 3, :] + \
             gr_truth[:, 3, :]*inv_pred[:, 0, :] + \
             gr_truth[:, 1, :]*inv_pred[:, 2, :] - \
             gr_truth[:, 2, :]*inv_pred[:, 1, :]

    loss_x = loss_x.unsqueeze(1)
    loss_y = loss_y.unsqueeze(1)
    loss_z = loss_z.unsqueeze(1)

    vec_norm_squared = loss_x*loss_x + loss_y*loss_y + loss_z*loss_z
    vec_norm = torch.squeeze(
                torch.sqrt(torch.max(vec_norm_squared, torch.ones_like(vec_norm_squared)*1e-10)))
    angles = (2*torch.atan2(vec_norm, loss_re)) / torch.pi

    return angles

def quaternion_norm(quaternion: torch.Tensor) -> torch.Tensor:
    r""" Calculates the norm of the quaternions.

    Args:
        quaternion (torch.Tensor): quaternion

    Returns:
        norm (torch.Tensor): norm of the quaternion

    """

    return torch.norm(quaternion, p=2, dim=1)**2


if __name__ == '__main__':
    # import random

    # # generate random point clouds
    # num_points = 1000
    # prediction = np.asarray([[random.random(), random.random(), random.random()] for i in range(num_points)], dtype=np.float32)
    # target = np.asarray([[random.random(), random.random(), random.random()] for i in range(num_points)], dtype=np.float32)

    # # calculate Hausdorff distances
    # import time
    # start = time.time()
    # dist_point = hausdorff_dist(prediction, target, htype='point_old')
    # end = time.time()
    # print('point-wise directed Hausdorff distance time: %f' % (end - start))

    # start = time.time()
    # dist_point_vectorized = hausdorff_dist(prediction, target, htype='point')
    # end = time.time()
    # print('point-wise directed Hausdorff distance (vectorized) time: %f' % (end - start))

    # print('point-wise directed Hausdorff distance (vectorized) == point-wise directed Hausdorff distance: %s' % torch.all(dist_point == dist_point_vectorized))


    from pyquaternion import Quaternion

    theta = 90
    print('Test cases 1/2/3: theta =', theta, 'deg')
    print('Test cases 1a/2a/3a: 2*theta =', 2*theta, 'deg \n')
    print('Test cases 1b/2b/3b: Multiplication in quaternion domain with rotated quaternion (theta = ', theta, 'deg) \n')

    theta_x = np.deg2rad(theta)
    theta_y = np.deg2rad(theta)
    theta_z = np.deg2rad(theta)
    rotation_x = np.array([[1, 0, 0],
                        [0, np.cos(theta_x), -np.sin(theta_x)],
                        [0, np.sin(theta_x), np.cos(theta_x)]])
    rotation_y = np.array([[np.cos(theta_y), 0, np.sin(theta_y)],
                        [0, 1, 0],
                        [-np.sin(theta_y), 0, np.cos(theta_y)]])
    rotation_z = np.array([[np.cos(theta_z), -np.sin(theta_z), 0],
                        [np.sin(theta_z), np.cos(theta_z), 0],
                        [0, 0, 1]])

    theta_x2 = np.deg2rad(2*theta)
    theta_y2 = np.deg2rad(2*theta)
    theta_z2 = np.deg2rad(2*theta)
    rotation_x2 = np.array([[1, 0, 0],
                        [0, np.cos(theta_x2), -np.sin(theta_x2)],
                        [0, np.sin(theta_x2), np.cos(theta_x2)]])
    rotation_y2 = np.array([[np.cos(theta_y2), 0, np.sin(theta_y2)],
                        [0, 1, 0],
                        [-np.sin(theta_y2), 0, np.cos(theta_y2)]])
    rotation_z2 = np.array([[np.cos(theta_z2), -np.sin(theta_z2), 0],
                        [np.sin(theta_z2), np.cos(theta_z2), 0],
                        [0, 0, 1]])

    rotation_test1 = rotation_x
    rotation_test2 = rotation_y @ rotation_x
    rotation_test3 = rotation_z @ rotation_y @ rotation_x
    q_ref = torch.tensor(list(Quaternion()))[np.newaxis,:,np.newaxis]
    q_test1 = torch.tensor(list(Quaternion(matrix=rotation_test1)))[np.newaxis,:,np.newaxis]
    q_test2 = torch.tensor(list(Quaternion(matrix=rotation_test2)))[np.newaxis,:,np.newaxis]
    q_test3 = torch.tensor(list(Quaternion(matrix=rotation_test3)))[np.newaxis,:,np.newaxis]

    rotation_test1a = rotation_x2
    rotation_test2a = rotation_y2 @ rotation_x2
    rotation_test3a = rotation_z2 @ rotation_y2 @ rotation_x2
    q_test1a = torch.tensor(list(Quaternion(matrix=rotation_test1a)))[np.newaxis,:,np.newaxis]
    q_test2a = torch.tensor(list(Quaternion(matrix=rotation_test2a)))[np.newaxis,:,np.newaxis]
    q_test3a = torch.tensor(list(Quaternion(matrix=rotation_test3a)))[np.newaxis,:,np.newaxis]

    q_ref = torch.tensor(list(Quaternion()))[np.newaxis,:,np.newaxis]

    q_test1b = torch.tensor(list(Quaternion(matrix=rotation_test1)*Quaternion(matrix=rotation_test1)))[np.newaxis,:,np.newaxis]
    q_test2b = torch.tensor(list(Quaternion(matrix=rotation_test2)*Quaternion(matrix=rotation_test2)))[np.newaxis,:,np.newaxis]
    q_test3b = torch.tensor(list(Quaternion(matrix=rotation_test3)*Quaternion(matrix=rotation_test3)))[np.newaxis,:,np.newaxis]

    print('q_ref: ', q_ref, '\n')
    
    print('q_test1: ', q_test1, '\n')
    print('q_test2: ', q_test2, '\n')
    print('q_test3: ', q_test3, '\n')

    print('q_test1a: ', q_test1a, '\n')
    print('q_test2a: ', q_test2a, '\n')
    print('q_test3a: ', q_test3a, '\n')

    print('q_test1b: ', q_test1b, '\n')
    print('q_test2b: ', q_test2b, '\n')
    print('q_test3b: ', q_test3b, '\n')

    print('Test ref: ', np.rad2deg(angular_distance_of_normal_vectors_of_the_quaternions(q_ref,q_ref).numpy()*torch.pi),'(not zero because of added eps) \n')
    print('Test 1 (theta, x-rot): ', np.rad2deg(angular_distance_of_normal_vectors_of_the_quaternions(q_ref,q_test1).numpy()*torch.pi))
    print('Test 2 (theta, yx-rot): ', np.rad2deg(angular_distance_of_normal_vectors_of_the_quaternions(q_ref,q_test2).numpy()*torch.pi))
    print('Test 3 (theta, zyx-rot): ', np.rad2deg(angular_distance_of_normal_vectors_of_the_quaternions(q_ref,q_test3).numpy()*torch.pi),'\n')

    print('Test 1a (2*theta, x-rot): ', np.rad2deg(angular_distance_of_normal_vectors_of_the_quaternions(q_ref,q_test1a).numpy())*torch.pi)
    print('Test 2a (2*theta, yx-rot): ', np.rad2deg(angular_distance_of_normal_vectors_of_the_quaternions(q_ref,q_test2a).numpy())*torch.pi)
    print('Test 3a (2*theta, zyx-rot): ', np.rad2deg(angular_distance_of_normal_vectors_of_the_quaternions(q_ref,q_test3a).numpy()*torch.pi), '\n')

    print('Test 1b (q_test1*q_test1, x-rot): ', np.rad2deg(angular_distance_of_normal_vectors_of_the_quaternions(q_ref,q_test1b).numpy())*torch.pi)
    print('Test 2b (q_test2*q_test2, yx-rot): ', np.rad2deg(angular_distance_of_normal_vectors_of_the_quaternions(q_ref,q_test2b).numpy())*torch.pi)
    print('Test 3b (q_test3*q_test3, zyx-rot): ', np.rad2deg(angular_distance_of_normal_vectors_of_the_quaternions(q_ref,q_test3b).numpy())*torch.pi, '\n')

    print('Test 1 (doubled function output, x-rot): ', np.rad2deg(2*angular_distance_of_normal_vectors_of_the_quaternions(q_ref,q_test1).numpy())*torch.pi)
    print('Test 2 (doubled function output, yx-rot): ', np.rad2deg(2*angular_distance_of_normal_vectors_of_the_quaternions(q_ref,q_test2).numpy())*torch.pi)
    print('Test 3 (doubled function output, zyx-rot): ', np.rad2deg(2*angular_distance_of_normal_vectors_of_the_quaternions(q_ref,q_test3).numpy()*torch.pi), '\n')