import torch
from src.math_helpers import angular_distance_of_normal_vectors_of_the_quaternions, quaternion_norm, get_rotation_matrix_from_quaternion

def normalize_vector(vec: torch.tensor) -> torch.tensor:
    batch = vec.shape[0]
    vec_mag = torch.sqrt(vec.pow(2).sum(2))# batch
    gpu = vec_mag.get_device()
    if gpu < 0:
        eps = torch.autograd.Variable(torch.FloatTensor([1e-8])).to(torch.device('cpu'))
    else:
        eps = torch.autograd.Variable(torch.FloatTensor([1e-8])).to(torch.device('cuda:%d' % gpu))
    vec_mag = torch.max(vec_mag, eps)
    vec_mag = vec_mag[..., None].expand(batch, vec.shape[1], 3)
    vec = vec/vec_mag
    return vec

def compute_rotation_matrix_from_ortho6d(poses: torch.tensor) -> torch.tensor:
    x_raw = poses[:, :, 0:3]
    y_raw = poses[:, :, 3:6]

    x = normalize_vector(x_raw)
    z = torch.linalg.cross(x, y_raw, dim=2)
    z = normalize_vector(z)
    y = torch.linalg.cross(z, x, dim=2)

    x = x.view(-1,poses.shape[1],3,1)
    y = y.view(-1,poses.shape[1],3,1)
    z = z.view(-1,poses.shape[1],3,1)
    matrix = torch.cat((x,y,z), 3)
    return matrix


class GeodesicLoss6D(torch.nn.Module):
    def __init__(self, eps=1e-7):
        super().__init__()
        self.eps = eps

    def forward(self, prediction, target):
        prediction = compute_rotation_matrix_from_ortho6d(prediction.view(prediction.shape[0],-1,6))
        with torch.no_grad():
            target = get_rotation_matrix_from_quaternion(target.view(target.shape[0],-1,4))
        # m = torch.bmm(prediction, target.transpose(1,2)) #batch*3*3
        m = torch.matmul(prediction, target.transpose(2,3)) #batch*N*3*3


        cos = (  m[...,0,0] + m[...,1,1] + m[...,2,2] - 1 )/2
        theta = torch.acos(torch.clamp(cos, -1+self.eps, 1-self.eps))

        return torch.mean(theta)


class CombinedLoss(torch.nn.Module):
    def __init__(self, parameters_to_estimate, location_parameters, rotation_parameters, shape_keys_parameters, scale_parameters, eps=1e-7):
        super().__init__()

        self.parameters_to_estimate = parameters_to_estimate

        try:
            self.location_parameters_index = [parameters_to_estimate.index(item) for item in location_parameters]
        except:
            self.location_parameters_index = []
        try:
            self.rotation_parameters_index = [parameters_to_estimate.index(item) for item in rotation_parameters]
        except:
            self.rotation_parameters_index = []
        try:
            self.shape_keys_parameters_index = [parameters_to_estimate.index(item) for item in shape_keys_parameters]
        except:
            self.shape_keys_parameters_index = []
        try:
            self.scale_parameters_index = [parameters_to_estimate.index(item) for item in scale_parameters]
        except:
            self.scale_parameters_index = []


        self.rotation_loss = GeodesicLoss6D()
        self.location_loss = torch.nn.HuberLoss()
        self.shape_keys_loss = torch.nn.MSELoss()
        self.scale_loss = torch.nn.MSELoss()

    def forward(self, prediction, target):

        loss = 0

        if len(self.location_parameters_index) > 0:
            location_prediction = prediction[:,:len(self.location_parameters_index)]
            location_target = target[:,self.location_parameters_index]
            location_loss = self.location_loss(location_prediction, location_target)

            loss += location_loss
        else:
            location_loss = torch.nan

        if len(self.shape_keys_parameters_index) > 0:
            shape_keys_prediction = prediction[:,len(self.location_parameters_index):len(self.location_parameters_index)+len(self.shape_keys_parameters_index)]
            shape_keys_target = target[:,self.shape_keys_parameters_index]
            shape_keys_loss = self.shape_keys_loss(shape_keys_prediction, shape_keys_target)

            loss += shape_keys_loss
        else:
            shape_keys_loss = torch.nan
        
        if len(self.scale_parameters_index) > 0:
            scale_prediction = prediction[:,len(self.location_parameters_index)+len(self.shape_keys_parameters_index):len(self.location_parameters_index)+len(self.shape_keys_parameters_index)+len(self.scale_parameters_index)]
            scale_target = target[:,self.scale_parameters_index]
            scale_loss = self.scale_loss(scale_prediction, scale_target)

            loss += scale_loss
        else:
            scale_loss = torch.nan

        if len(self.rotation_parameters_index) > 0:
            rotation_prediction = prediction[:,len(self.location_parameters_index)+len(self.shape_keys_parameters_index)+len(self.scale_parameters_index):]
            rotation_target = target[:,self.rotation_parameters_index]
            rotation_loss = self.rotation_loss(rotation_prediction, rotation_target)

            loss += rotation_loss
        else:
            rotation_loss = torch.nan


        return loss, location_loss, shape_keys_loss, scale_loss, rotation_loss