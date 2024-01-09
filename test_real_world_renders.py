import torch
import os
import numpy as np
from pandas import read_csv
import pandas as pd
import argparse
from joblib import Parallel, delayed
import tqdm
import shutil
from scipy.spatial import KDTree
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import cv2

from bezierppm import BezierPPM
import trimesh
from bezierppm.plotting_helpers import plot_distances

from src.swin_transformer_v2 import SwinTransformerV2
from src.ppm_helpers import map_output_to_ppm_dict

path_to_ref_ply = "/Users/felixperfler/Downloads/Meshes/PC10_00826_target.ply"
path_to_ear = "/Users/felixperfler/Downloads/Export/"
id = "b8410768-c15b-42d8-a987-185f363dca27"
path_to_weights = "/Users/felixperfler/Downloads/model_249.pth"

ppm_full = list(BezierPPM().get_parameter_dict().keys())
ppm_params_to_estimate = [item for item in ppm_full]
ppm_params_location = [item for item in ppm_params_to_estimate if 'Location' in item]
ppm_params_rotation = [item for item in ppm_params_to_estimate if 'Rotation' in item]
ppm_params_scale = [item for item in ppm_params_to_estimate if 'Scale' in item]
ppm_params_shape_keys = [item for item in ppm_params_to_estimate if 'Shape_key' in item]

len_model_prediction = len(ppm_params_to_estimate) + len(ppm_params_rotation)//2

ppm_params_rotation_index = [ppm_full.index(x) for x in ppm_params_rotation] if ppm_params_rotation is not None else None
ppm_params_shape_keys_index = [ppm_full.index(x) for x in ppm_params_shape_keys] if ppm_params_shape_keys is not None else None
ppm_params_scale_index = [ppm_full.index(x) for x in ppm_params_scale] if ppm_params_scale is not None else None
ppm_params_location_index = [ppm_full.index(x) for x in ppm_params_location] if ppm_params_location is not None else None


model = SwinTransformerV2(
                img_size=256,
                in_chans=25,
                num_classes=len_model_prediction,
                window_size=8,
                depths = [2, 3, 2],
                num_heads = [32, 64, 128],
                weights = torch.tensor(np.ones(7))
            )

checkpoint = torch.load(path_to_weights, map_location=torch.device('cpu'))
model.load_state_dict(checkpoint['model_state_dict'])

model.eval()

img = []

for i in range(25):
    img.append(
            cv2.imread(path_to_ear+f'images/{id}/{i}.png', 0)
        )
# for i in  range(25):
#     img.append(
#         cv2.imread(path_to_ear+f'/depth/{id}/{i}.exr', 0)
#         )

input = np.stack(img).astype(np.float32) / 255.0
input = torch.tensor(input).unsqueeze(0)

with torch.no_grad():
    prediction = model(input)[0]

prediction_export = map_output_to_ppm_dict(
            prediction=prediction,
            ppm_params_rotation_index=ppm_params_rotation_index,
            ppm_params_shape_keys_index=ppm_params_shape_keys_index,
            ppm_params_scale_index=ppm_params_scale_index,
            ppm_params_location_index=ppm_params_location_index,
            ppm_params_labels_full=ppm_full,
        )


conversion_factor = 0.1923
# multiply with conversion factor for all lo9cation params
for parameter in ppm_params_location:
    prediction_export[parameter] *= conversion_factor

ppm_prediction = BezierPPM(from_dict=prediction_export)
ppm_prediction_point_cloud = np.array(ppm_prediction.points)

ppm_prediction.export_blend('/Users/felixperfler/Downloads/Export/haha.blend')


mesh = trimesh.load(path_to_ref_ply)
points = np.array(mesh.vertices)

plot_distances(ppm_prediction_point_cloud, points)