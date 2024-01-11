import torch
import os
import numpy as np
import pandas as pd
import cv2
# enable OPENCV_IO_ENABLE_OPENEXR
os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'
from tqdm import tqdm
import trimesh

from bezierppm import BezierPPM

from src.swin_transformer_v2 import SwinTransformerV2
from src.ppm_helpers import map_output_to_ppm_dict
from src.validation_metrics import signed_distances, minimal_distances, _completeness, _hausdorff, _rmse, _chamfer_distance

data_dir = 'Real World Data/'
path_to_weights = "model_249.pth"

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
                in_chans=50,
                num_classes=len_model_prediction,
                window_size=8,
                depths = [2, 3, 2],
                num_heads = [32, 64, 128],
                weights = torch.tensor(np.ones(7))
            )

checkpoint = torch.load(path_to_weights, map_location=torch.device('cpu'))
model.load_state_dict(checkpoint['model_state_dict'])

model.eval()

ids: list['str'] = []
hausdorff: list[float] = []
rmse: list[float] = []
completeness_score_1mm: list[float] = []
completeness_score_2mm: list[float] = []
chamfer_distance: list[float] = []

for id in tqdm(os.listdir(data_dir+'Export/images')):
    if id == '.DS_Store':
        continue

    img = []

    for i in range(25):
        img.append(
                cv2.imread(f'{data_dir}Export/images/{id}/{i}.png', 0)
            )
    for i in  range(25):
        img.append(
            cv2.imread(f'{data_dir}Export/depth/{id}/{i}.exr', 0)
            )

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


    ppm_prediction = BezierPPM(from_dict=prediction_export)
    ppm_prediction_point_cloud = np.array(ppm_prediction.points)

    mesh = trimesh.load(f'{data_dir}Meshes/{id}.ply')
    points = np.array(mesh.vertices)

    distances_direction1 = minimal_distances(points, ppm_prediction_point_cloud)
    distances_direction2 = minimal_distances(ppm_prediction_point_cloud, points)
    sign_distances = signed_distances(points, ppm_prediction_point_cloud)

    hausdorff.append(_hausdorff(distances_direction1, distances_direction2))
    rmse.append(_rmse(sign_distances))
    completeness_score_1mm.append(_completeness(sign_distances, 1))
    completeness_score_2mm.append(_completeness(sign_distances, 2))
    chamfer_distance.append(_chamfer_distance(distances_direction1, distances_direction2))
    ids.append(id)

print(f"Hausdorff: {np.mean(hausdorff)}, RMSE: {np.mean(rmse)}, Completeness 1mm: {np.mean(completeness_score_1mm)}, Completeness 2mm: {np.mean(completeness_score_2mm)}, Chamfer Distance: {np.mean(chamfer_distance)}")

pd.DataFrame(
    {
        'id': ids,
        'hausdorff': hausdorff,
        'rmse': rmse,
        'completeness_score_1mm': completeness_score_1mm,
        'completeness_score_2mm': completeness_score_2mm,
        'chamfer_distance': chamfer_distance,
    }
).to_csv('real_world_data_metrics.csv', index=False)
