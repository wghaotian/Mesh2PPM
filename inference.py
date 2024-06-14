import tempfile

import torch
import numpy as np
import cv2
import trimesh

import bpy
from bezierppm import BezierPPM
from bezierppm.render_helpers import render
from bezierppm.math_helpers import minimal_distances

from src.swin_transformer_v2 import SwinTransformerV2
from src.ppm_helpers import map_output_to_ppm_dict
from create_data import get_camera_position

def get_model_input(path_to_mesh=None) -> np.ndarray:
    camera_positions, camera_position_reference = get_camera_position()
    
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
                in_chans=25,
                num_classes=188,
                window_size=4,
                depths = [2, 3, 2],
                num_heads = [32, 64, 128],
                weights = torch.ones(4)
            )

model.load_state_dict(torch.load("/Users/felixperfler/Desktop/model_499.pth", map_location=torch.device('cpu'))["model_state_dict"])
model.eval()

data = get_model_input(path_to_mesh="/Users/felixperfler/Desktop/lala.stl")
target_cloud = np.array(trimesh.load_mesh("/Users/felixperfler/Desktop/lala.stl").vertices)
# data = get_model_input()

out = model(torch.tensor(data).unsqueeze(0))

ppm_params_labels_full = list(BezierPPM().get_parameter_dict().keys())

ppm_params_rotation_index = [ppm_params_labels_full.index(x) for x in ppm_params_labels_full if 'Rotation' in x and 'Parent' not in x]
ppm_params_shape_keys_index = [ppm_params_labels_full.index(x) for x in ppm_params_labels_full if 'Shape' in x]
ppm_params_scale_index = [ppm_params_labels_full.index(x) for x in ppm_params_labels_full if 'Scale' in x and 'Parent' not in x]
ppm_params_location_index = [ppm_params_labels_full.index(x) for x in ppm_params_labels_full if 'Location' in x and 'Parent' not in x]

ppm = BezierPPM(from_dict=map_output_to_ppm_dict(out[0].detach(),
                                                    ppm_params_rotation_index,
                                                    ppm_params_shape_keys_index,
                                                    ppm_params_scale_index,
                                                    ppm_params_location_index,
                                                    ppm_params_labels_full))

print(minimal_distances(target_cloud, ppm).mean())
