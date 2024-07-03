import tempfile

import torch
import numpy as np
import cv2
import trimesh
import csv

import bpy
from bezierppm import BezierPPM
from bezierppm.render_helpers import render
from bezierppm.math_helpers import minimal_distances

from src.swin_transformer_v2 import SwinTransformerV2
from src.math_helpers import get_quaternion_from_rotation_matrix, compute_rotation_matrix_from_ortho6d
from create_data import get_camera_position

def get_model_input(path_to_mesh=None) -> np.ndarray:
    camera_positions, camera_position_reference = get_camera_position(cam_radius=0.2)

    BezierPPM().points
    bpy.ops.object.select_all(action='DESELECT')
    bpy.data.objects['Mesh'].select_set(True)
    bpy.ops.object.delete()
    if path_to_mesh:
        bpy.ops.import_mesh.stl(filepath=path_to_mesh)
    else:
        BezierPPM().points
        
    tempdir = tempfile.TemporaryDirectory().name
    data = []

    for i in range(camera_positions.shape[1]):

        if i in [0, 2, 4, 10, 12, 14, 20, 22, 24]:
            render(
                dirpath=tempdir,
                filename="img",
                camera_location=camera_positions[:,i],
                camera_location_reference=camera_position_reference,
                light_shape='SQUARE',
                light_power=350000,
                # light_power=200000,
                light_location=[-0.01*1000, 0.15*1000, 0.1*1000],
                depth=False
            )

            data.append(cv2.imread(tempdir+'/img.png', 0))

    return np.stack(data).astype(np.float32) / 255.0

model = SwinTransformerV2(
                img_size=256,
                in_chans=9,
                num_classes=188,
                window_size=4,
                depths = [2, 3, 2],
                num_heads = [32, 64, 128],
                weights = torch.ones(4)
            )

model.load_state_dict(torch.load("/Users/felixperfler/Desktop/model_480.pth", map_location=torch.device('cpu'))["model_state_dict"])
model.eval()

data = get_model_input(path_to_mesh="/Users/felixperfler/Desktop/Local Real World/target.stl")
target_cloud = np.array(trimesh.load_mesh("/Users/felixperfler/Desktop/Local Real World/target.stl").vertices)
# data = get_model_input()
all_parameters = []
with open(f'./configurations/PPM Parameters.csv', mode ='r') as file:
    csvFile = csv.reader(file)
    for lines in csvFile:
        all_parameters.append(lines[0])

location_parameters = [param for param in all_parameters if 'Location' in param and 'Parent' not in param]
location_global_parameters = [param for param in all_parameters if 'Location' in param and 'Parent' in param]

rotation_parameters = [param for param in all_parameters if 'Rotation' in param and 'Parent' not in param]
rotation_global_parameters = [param for param in all_parameters if 'Rotation' in param and 'Parent' in param]

scale_parameters = [param for param in all_parameters if 'Scale' in param and 'Parent' not in param]
scale_global_parameters = [param for param in all_parameters if 'Scale' in param and 'Parent' in param]

shape_parameters = [param for param in all_parameters if 'Shape' in param]


with torch.no_grad():
    print(out := model(torch.tensor(data).unsqueeze(0)))

    location_parameters=location_parameters
    rotation_parameters=rotation_parameters
    scale_parameters=scale_parameters
    shape_parameters=shape_parameters
    location_prediction=out[:,:len(location_parameters)][0].detach().cpu()
    rotation_prediction=out[:, len(location_parameters)+len(scale_parameters)+len(shape_parameters):][0].detach().cpu()
    scale_prediction=out[:, len(location_parameters):len(location_parameters)+len(scale_parameters)][0].detach().cpu()
    shape_prediction=out[:, len(location_parameters)+len(scale_parameters):len(location_parameters)+len(scale_parameters)+len(shape_parameters)][0].detach().cpu()
        

    prediction_ppm = {}
    rotation_prediction=get_quaternion_from_rotation_matrix(compute_rotation_matrix_from_ortho6d(rotation_prediction.view(-1,6)[np.newaxis,...]))[0].view(-1)
    
    for i, parameter in enumerate(location_parameters):
        prediction_ppm[parameter] = location_prediction[i].item() / 1000
        
    for i, parameter in enumerate(rotation_parameters):
        prediction_ppm[parameter] = rotation_prediction[i].item()
        
    for i, parameter in enumerate(scale_parameters):
        prediction_ppm[parameter] = scale_prediction[i].item()
        
    for i, parameter in enumerate(shape_parameters):
        prediction_ppm[parameter] = shape_prediction[i].item()
        
    BezierPPM(from_dict=prediction_ppm).export_stl(file="/Users/felixperfler/Desktop/Local Real World/prediction.stl")
    BezierPPM(from_dict=prediction_ppm).export_blend(file="/Users/felixperfler/Desktop/Local Real World/prediction.blend")
    predicted_cloud = np.array(trimesh.load_mesh("/Users/felixperfler/Desktop/Local Real World/prediction.stl").vertices)

    minimal_distances_direction_1 = minimal_distances(predicted_cloud, target_cloud)
    minimal_distances_direction_2 = minimal_distances(target_cloud, predicted_cloud)
    
    if predicted_cloud.shape[0] == target_cloud.shape[0]:
        distances = np.sqrt(np.sum((predicted_cloud-target_cloud)**2, axis=1))
    else:
        distances = minimal_distances_direction_1

    print(
        " RMSE", np.sqrt(np.mean(distances**2)), "\n",
        "Completeness 1mm", np.sum(distances < 1) / distances.shape[0], "\n",
        "Hausdorff Distance", np.max([np.max(distances), np.max(distances)]), "\n",
        "Chamfer Distance", np.mean(minimal_distances_direction_1) + np.mean(minimal_distances_direction_2)
    )
