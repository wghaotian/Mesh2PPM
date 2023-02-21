from scipy.spatial.distance import directed_hausdorff
import numpy as np
import math
import torch
# import os
# os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"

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

def angular_distance_of_normal_vectors_of_the_quaternions_old(prediction, gr_truth):
        # normalize quaternions
        prediction_norm = torch.norm(prediction, p=2, dim=1)
        prediction = prediction / prediction_norm.unsqueeze(1).repeat(1, 4, 1)

        gr_truth_norm = torch.norm(gr_truth, p=2, dim=1)
        gr_truth = gr_truth / gr_truth_norm.unsqueeze(1).repeat(1, 4, 1)

        # calculate cross product
        q_pred = -prediction
        loss_x = gr_truth[:, 2, :] * q_pred[:, 3, :] - gr_truth[:, 3, :] * q_pred[:, 2, :]
        loss_y = gr_truth[:, 3, :] * q_pred[:, 1, :] - gr_truth[:, 1, :] * q_pred[:, 3, :]
        loss_z = gr_truth[:, 1, :] * q_pred[:, 2, :] - gr_truth[:, 2, :] * q_pred[:, 1, :]
        loss_re = -gr_truth[:, 1, :] * q_pred[:, 1, :] - gr_truth[:, 2, :] * q_pred[:, 2, :] - gr_truth[:, 3, :] * q_pred[:, 3, :]

        loss_x = loss_x.unsqueeze(1)
        loss_y = loss_y.unsqueeze(1)
        loss_z = loss_z.unsqueeze(1)
        
        # calculate dot product
        dot = loss_x * loss_x + loss_y * loss_y + loss_z * loss_z
        eps = torch.ones_like(dot) * 1e-8

        vec_diff = torch.sqrt(torch.max(dot, eps))
        real_diff = torch.sign(loss_re) * torch.abs(loss_re)
        real_diff = real_diff.unsqueeze(1)
        
        loss = torch.atan2(vec_diff, real_diff) / (torch.tensor(math.pi))

        return torch.mean(loss)

def angular_distance_of_normal_vectors_of_the_quaternions(prediction, gr_truth):
    # Multiply rotation angles by factor 2 because the original implementation considers q = cos(Theta) + j*sin(Theta) + k*sin(Theta) + l*sin(Theta);
    # Apply clamping using eps_acos because torch.acos() and torch.asin() cause a diverging gradient for arguments of -1 and 1 
    
    # Comment by Nicki: I do not think that the following is necessary, and more importantly, I do not think that it does what you think it does.
    # Modifying the angle in this way only works in the first component, since the 2nd-4th are of the form (x,y,z)*sin(theta/2), so arcsin-ing, followed
    # by multiplication with 2, followed by sin-ing produces something, but surely not the desired thing. Hence, I commented it all 
    
    # eps_acos = torch.finfo(torch.float32).eps
    # prediction[:, 0, :] = torch.cos(torch.acos(torch.clamp(prediction[:, 0, :].clone(), -1+eps_acos, 1-eps_acos))*2)
    # prediction[:, 1:4, :] = torch.sin(torch.asin(torch.clamp(prediction[:, 1:4, :].clone(), -1+eps_acos, 1-eps_acos))*2)
    
    # gr_truth[:, 0, :] = torch.cos(torch.acos(torch.clamp(gr_truth[:, 0, :].clone(), -1+eps_acos, 1-eps_acos))*2)
    # gr_truth[:, 1:4, :] = torch.sin(torch.asin(torch.clamp(gr_truth[:, 1:4, :].clone(), -1+eps_acos, 1-eps_acos))*2)

    # Normalize quaternions
    
    # Comment by Nicki: Ground truth is already normalized (not after what you did before, though). Commented
    # The Prediction could be non-normalized, but deviation from unit norm should probably be penalized in training. Add to loss?
    # If normalization is not performed here, the loss automatically captures deviations!! Hence commented for prediction as well. 
    # prediction_norm = torch.norm(prediction, p=2, dim=1)
    # prediction = prediction / prediction_norm.unsqueeze(1).repeat(1, 4, 1)
    #
    #
    #gr_truth_norm = torch.norm(gr_truth, p=2, dim=1)
    #gr_truth = gr_truth / gr_truth_norm.unsqueeze(1).repeat(1, 4, 1)

    # Comment by Nicki: I commented this, see below.
    # # Calculate dot product
    # q_pred = -prediction # Please don't, this only makes everything harder to read.
    # loss_re = -gr_truth[:,0,:]*q_pred[:,0,:] - gr_truth[:,1,:]*q_pred[:,1,:] - gr_truth[:,2,:]*q_pred[:,2,:] - gr_truth[:,3,:]*q_pred[:,3,:]
    #
    # # Calculate cross product
    #loss_x = gr_truth[:, 0, :]*q_pred[:, 1, :] + q_pred[:, 0, :]*gr_truth[:, 1, :] + gr_truth[:, 2, :]*q_pred[:, 3, :] - gr_truth[:, 3, :]*q_pred[:, 2, :]
    #loss_y = gr_truth[:, 0, :]*q_pred[:, 2, :] + q_pred[:, 0, :]*gr_truth[:, 2, :] + gr_truth[:, 3, :]*q_pred[:, 1, :] - gr_truth[:, 1, :]*q_pred[:, 3, :]
    #loss_z = gr_truth[:, 0, :]*q_pred[:, 3, :] + q_pred[:, 0, :]*gr_truth[:, 3, :] + gr_truth[:, 1, :]*q_pred[:, 2, :] - gr_truth[:, 2, :]*q_pred[:, 1, :]
    
    # Comments by Nicki: In the referenced paper, the authors assume that the quaternions are pure (first entry equals zero), such that 
    # calculation of the inverse quaternion (required to compute the difference/transition quaternion) is particulary easy. 
    # What is actually desired is the true difference quaternion, hence we first need to determine the inverse of the prediction.
    # The code below can surely be optimized. Right now its optimized for readability.
    
    # To conjugate a quaternion, just change the sign of the vector / imaginary components
    conj_pred = prediction
    conj_pred[:,1:4,:] = -prediction[:,1:4,:]
    # The inverse quaternion equals the conjugate, up to division by the norm squared
    prediction_norm_squared = torch.norm(prediction, p=2, dim=1)**2
    inv_pred = conj_pred / prediction_norm_squared.unsqueeze(1).repeat(1, 4, 1)
    
    # The difference quaternion d is defined as d = q_1 q_2^{-1}. For us, q_1 is the ground_truth, q_2^{-1} is inv_pred
    # Below, we compute the quaternion product. Note that we can save code lines by doing the conjugation above implicitly in the formulas,
    # but then the code is not as easy to understand. Do at your own risk. The original code above seems to be correct up to # the computation of the inverse quaternion, which assumed pureness and norm 1. 
    
    # I don't quite understand why the difference quaternion is not stored in a tensor of the same size instead, but be that as it may.
    # Real part (angle part) of the difference quaternion 
    loss_re = gr_truth[:,0,:]*inv_pred[:,0,:] - gr_truth[:,1,:]*inv_pred[:,1,:] - gr_truth[:,2,:]*inv_pred[:,2,:] - gr_truth[:,3,:]*inv_pred[:,3,:]
    
    # Imaginary parts (axis parts) of the difference quaternion 
    loss_x = gr_truth[:, 0, :]*inv_pred[:, 1, :] + gr_truth[:, 1, :]*inv_pred[:, 0, :] + gr_truth[:, 2, :]*inv_pred[:, 3, :] - gr_truth[:, 3, :]*inv_pred[:, 2, :]
    loss_y = gr_truth[:, 0, :]*inv_pred[:, 2, :] + gr_truth[:, 2, :]*inv_pred[:, 0, :] + gr_truth[:, 3, :]*inv_pred[:, 1, :] - gr_truth[:, 1, :]*inv_pred[:, 3, :]
    loss_z = gr_truth[:, 0, :]*inv_pred[:, 3, :] + gr_truth[:, 3, :]*inv_pred[:, 0, :] + gr_truth[:, 1, :]*inv_pred[:, 2, :] - gr_truth[:, 2, :]*inv_pred[:, 1, :]

    # Comment by Nicki: There is probably a reason for doing this
    # loss_re = loss_re.unsqueeze(1) # Moved this here for consistency 
    loss_x = loss_x.unsqueeze(1)
    loss_y = loss_y.unsqueeze(1)
    loss_z = loss_z.unsqueeze(1)
    
    # Comment by Nicki: So far, we have just computed the difference quaternion and we could just compare it to the 
    # quaternion identity (1,0,0,0) to compute a regular Euclidean loss between the quaternions. In fact, do so for the vector 
    # part at least: 

    # Norm squared of the vector/axis part of difference quaternion. This could be done with torch.norm if the difference 
    # quaternions were stored in a tensor
    vec_norm_squared = loss_x*loss_x + loss_y*loss_y + loss_z*loss_z
    # eps = torch.ones_like(dot)*1e-10 # This was already commented, 
    
    # Take square root -> Norm
    vec_norm = torch.sqrt(torch.max(vec_norm_squared, torch.ones_like(vec_norm_squared)*1e-10))
    
    # loss = torch.atan2(vec_diff, real_diff) / (torch.tensor(math.pi))  # This was already commented, 
    # Comment by Nicki: Taking atan here (i.e., considering the angle instead of the raw value) limits the error to a smaller 
    # interval. As a consequence, large deviations are not penalized as strongly. I cannot quite say if this is desired or not, but # it feels like there is no big reason why this would work much better than ||q_diff - (1,0,0,0)||.
    # angles = torch.atan2(vec_norm, loss_re) / (torch.tensor(math.pi))

    vec_norm=torch.squeeze(vec_norm)

    # angles = torch.norm(vec_norm-loss_re, p=2, dim=0)
    angles = (2*torch.atan2(vec_norm, loss_re)) / torch.pi
    # angles = (2*torch.acos(abs(loss_re))) / torch.pi

    # return torch.squeeze(angles)
    return angles

def quaternion_norm(quaternion):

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