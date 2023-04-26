r"""Math helper functions."""
from scipy.spatial.distance import directed_hausdorff
import numpy as np
import torch

def hausdorff_dist(
    prediction: torch.Tensor,
    target: torch.Tensor,
    htype: str='dir',
    device: str='cpu') -> torch.Tensor:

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
            prediction = torch.from_numpy(prediction).to(device)
        if isinstance(target, np.ndarray):
            target = torch.from_numpy(target).to(device)

        dist = torch.zeros(prediction.shape[0], dtype=torch.float32)
        for idx_pred in range(dist.shape[0]):
            dist_min_direction_1 = torch.min(torch.linalg.norm(prediction[idx_pred]-target, axis=1))
            dist_min_direction_2 = torch.min(torch.linalg.norm(target-prediction[idx_pred], axis=1))
            dist[idx_pred] = torch.max(dist_min_direction_1, dist_min_direction_2)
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
    angles = (2*torch.atan2(vec_norm, loss_re)) / (2*torch.pi)

    return angles

def quaternion_norm(quaternion: torch.Tensor) -> torch.Tensor:
    r""" Calculates the norm of the quaternions.

    Args:
        quaternion (torch.Tensor): quaternion

    Returns:
        norm (torch.Tensor): norm of the quaternion

    """

    return torch.norm(quaternion, p=2, dim=1)**2

def get_rotation_matrix_from_quaternion(Q:torch.Tensor) -> torch.Tensor:
    """
    Returns a rotation matrix from a quaternion.

    Args:
        Q (torch.Tensor): Quaternion of shape (Nbatch,N,4)
    Returns:
        torch.Tensor: Rotation matrix of shape (Nbatch,N,3,3)
    """

    R = torch.zeros((Q.shape[0],Q.shape[1],3,3), dtype=Q.dtype, device=Q.device)

    R[...,0,0] = 2*(Q[...,0]**2 + Q[...,1]**2) - 1
    R[...,0,1] = 2*(Q[...,1]*Q[...,2] - Q[...,0]*Q[...,3])
    R[...,0,2] = 2*(Q[...,1]*Q[...,3] + Q[...,0]*Q[...,2])
    R[...,1,0] = 2*(Q[...,1]*Q[...,2] + Q[...,0]*Q[...,3])
    R[...,1,1] = 2*(Q[...,0]**2 + Q[...,2]**2) - 1
    R[...,1,2] = 2*(Q[...,2]*Q[...,3] - Q[...,0]*Q[...,1])
    R[...,2,0] = 2*(Q[...,1]*Q[...,3] - Q[...,0]*Q[...,2])
    R[...,2,1] = 2*(Q[...,2]*Q[...,3] + Q[...,0]*Q[...,1])
    R[...,2,2] = 2*(Q[...,0]**2 + Q[...,3]**2) - 1

    return R    

def get_quaternion_from_rotation_matrix(R:torch.tensor) -> torch.tensor:
    """
    Returns a quaternion from a rotation matrix.

    Args:
        R (np.ndarray): Rotation matrix of shape (Nbatch,N,3,3)
    Returns:
        np.ndarray: Quaternion of shape (Nbatch,N,4)
    """
    Q = torch.zeros((R.shape[0],R.shape[1],4), dtype=R.dtype, device=R.device)

    Q[...,0] = torch.sqrt(1 + R[...,0,0] + R[...,1,1] + R[...,2,2]) / 2
    Q[...,1] = (R[...,2,1] - R[...,1,2]) / (4*Q[...,0])
    Q[...,2] = (R[...,0,2] - R[...,2,0]) / (4*Q[...,0])
    Q[...,3] = (R[...,1,0] - R[...,0,1]) / (4*Q[...,0])
    return Q

def gram_schmidt_mapping(x: torch.Tensor) -> torch.Tensor:
    """Gram Schmidt mapping
    
    Args:
        x (torch.Tensor): input tensor of shape (Nbatch, N, 4)
        
    Returns:
        torch.Tensor: output tensor of shape (Nbatch, N, 3, 3)
    """

    B = get_rotation_matrix_from_quaternion(x)
    B = B[..., :3]

    b1 = torch.nn.functional.normalize(B[..., 0], p=2, dim=-1)
    b2 = torch.nn.functional.normalize(B[..., 1] - torch.einsum('ij,ijk->ijk', torch.einsum('ijk,ijk->ij',b1,B[..., 1]),b1), p=2, dim=-1)
    b3 = torch.linalg.cross(b1, b2)

    return torch.stack([b1, b2, b3], dim=2).mT.squeeze(-1)
