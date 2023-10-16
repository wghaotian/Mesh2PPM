# %%
import torch
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from bezierppm import BezierPPM
import cv2

from src.swin_transformer_v2 import SwinTransformerV2
from src.ppm_helpers import map_output_to_ppm_dict
# %%
EPOCH = 499
MODEL_PATH = f'/Volumes/SONICOM3/Mesh2PPM Concept Paper/Location Model/logs_no_depth/model_{EPOCH}.pth'
SAMPLE_ID = '0a611fab-d785-44be-be6e-0f41fe82aca7'
DATAPATH = '/Volumes/SONICOM3/Mesh2PPM Concept Paper/Location Data/train'
# %%
ppm_full = list(BezierPPM().get_parameter_dict().keys())
ppm_params_to_estimate = [item for item in ppm_full if 'Location' in item and 'Parent' not in item]

ppm_params_location = [item for item in ppm_full if 'Location' in item and 'Parent' not in item]
ppm_params_rotation = [item for item in ppm_full if 'Rotation' in item and 'Parent' not in item]
ppm_params_scale = [item for item in ppm_full if 'Scale' in item and 'Parent' not in item]
ppm_params_shape_keys = [item for item in ppm_full if 'Shape_key' in item and 'Parent' not in item]

ppm_params_rotation_index = [list(ppm_full).index(x) for x in ppm_params_rotation] if ppm_params_rotation is not None else None
ppm_params_shape_keys_index = [list(ppm_full).index(x) for x in ppm_params_shape_keys] if ppm_params_shape_keys is not None else None
ppm_params_scale_index = [list(ppm_full).index(x) for x in ppm_params_scale] if ppm_params_scale is not None else None
ppm_params_location_index = [list(ppm_full).index(x) for x in ppm_params_location] if ppm_params_location is not None else None





model = SwinTransformerV2(
    img_size=256,
    in_chans=25,
    # num_classes=int(len(ppm_params_to_estimate)/4 * 6),
    num_classes=len(ppm_params_to_estimate),
    window_size=8,
    depths = [2, 3, 2],
    num_heads = [32, 64, 128],
)

checkpoint = torch.load(MODEL_PATH, map_location=torch.device('cpu'))
model.load_state_dict(checkpoint['model_state_dict'])
epoch = checkpoint['epoch']

model.eval()
model
# %%
img_dir = os.path.join(DATAPATH, 'images' ,SAMPLE_ID)
for i in range(25):
    img_path = os.path.join(img_dir, f'{i}.png')
    img = cv2.imread(img_path, 0)
    if i == 0:
        img_stack = img
    else:
        img_stack = np.dstack((img_stack, img))
img_stack = img_stack.astype(np.float32) / 255.0
img_stack = torch.tensor(np.swapaxes(img_stack, 0, 2))

# %%

with torch.no_grad():
    prediction = model(img_stack[np.newaxis])[0]

ppm = BezierPPM(from_dict=map_output_to_ppm_dict(prediction, [], [], [], ppm_params_location_index, list(ppm_full)))
ppm.render(
    resolution=256,
    file_path='/Users/felixperfler/Desktop',
    file_name=f'img_{EPOCH}',
    depth=False,)
# %%
