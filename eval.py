import os
import torch
import cv2
import numpy as np
from pyntcloud import PyntCloud
from pandas import read_csv
from ppm import PPM
from ppm.math_helpers import minimal_distances
from ppm.plotting_helpers import plot_distances

os.environ["OPENCV_IO_ENABLE_OPENEXR"]="1"

from src.swin_transformer_v2 import SwinTransformerV2
from src.ppm_helpers import map_output_to_ppm_dict


MODEL_PATH = 'trained_models/swin_transformer_adam_baseline_499.pth'
DEPTH = True
DATA_ID = '0da55ddf-5633-449b-a7f5-79d45264c0b8'
DATAPATH = '/Users/felixperfler/Documents/ISF/Mesh2PPM/dataset/test'
PARAMETERS_TO_ESTIMATE = 'all'


if PARAMETERS_TO_ESTIMATE == 'all':
    ppm_params_to_estimate = [item[0] for item in read_csv('resources/PPM_params_all.csv', header=None).values]
    len_prediciton = 189
elif PARAMETERS_TO_ESTIMATE == 'location':
    ppm_params_to_estimate = [item[0] for item in read_csv('resources/PPM_params_location.csv', header=None).values]
    len_prediciton = len(ppm_params_to_estimate)
elif PARAMETERS_TO_ESTIMATE == 'rotation':
    ppm_params_to_estimate = [item[0] for item in read_csv('resources/PPM_params_rotation.csv', header=None).values]
    len_prediciton = (len(ppm_params_to_estimate)*6)//4
elif PARAMETERS_TO_ESTIMATE == 'scale':
    ppm_params_to_estimate = [item[0] for item in read_csv('resources/PPM_params_scale.csv', header=None).values]
    len_prediciton = len(ppm_params_to_estimate)
elif PARAMETERS_TO_ESTIMATE == 'shape_keys':
    ppm_params_to_estimate = [item[0] for item in read_csv('resources/PPM_params_shape_keys.csv', header=None).values]
    len_prediciton = len(ppm_params_to_estimate)
elif PARAMETERS_TO_ESTIMATE == 'location_rotation':
    ppm_params_to_estimate = [item[0] for item in read_csv('resources/PPM_params_rotation.csv', header=None).values]
    len_prediciton = (len(ppm_params_to_estimate)*6)//4
    ppm_params_to_estimate_location = [item[0] for item in read_csv('resources/PPM_params_location.csv', header=None).values]
    len_prediciton += len(ppm_params_to_estimate_location)
    ppm_params_to_estimate += ppm_params_to_estimate_location

ppm_params_labels_full = [item[0] for item in read_csv('resources/PPM_params_default_v1.csv', header=None).values]
ppm_params_location = [item[0] for item in read_csv('resources/PPM_params_location.csv', header=None).values]
ppm_params_rotation = [item[0] for item in read_csv('resources/PPM_params_rotation.csv', header=None).values]
ppm_params_scale = [item[0] for item in read_csv('resources/PPM_params_scale.csv', header=None).values]
ppm_params_shape_keys = [item[0] for item in read_csv('resources/PPM_params_shape_keys.csv', header=None).values]

ppm_params_rotation_index = [ppm_params_labels_full.index(x) for x in ppm_params_rotation] if ppm_params_rotation is not None else None
ppm_params_shape_keys_index = [ppm_params_labels_full.index(x) for x in ppm_params_shape_keys] if ppm_params_shape_keys is not None else None
ppm_params_scale_index = [ppm_params_labels_full.index(x) for x in ppm_params_scale] if ppm_params_scale is not None else None
ppm_params_location_index = [ppm_params_labels_full.index(x) for x in ppm_params_location] if ppm_params_location is not None else None

def return_data_given_id(dataset_path, id, depth, ppm_params_to_estimate):
    item = {}

    img = []
    for i in range(len(os.listdir(dataset_path + f'/images/{id}'))):
        img.append(
                (cv2.normalize(
                    cv2.imread(dataset_path+f'/images/{id}/{i}.png', 0),
                    None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
                ).astype(np.float32) / 255.0
                )
    if depth:
        for i in range(len(os.listdir(dataset_path + f'/depth/{id}'))):
                img.append(
                    cv2.cvtColor(
                        (cv2.normalize(
                            cv2.imread(dataset_path+f'/depth/{id}/{i}.exr', cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH),
                            None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U))
                    , cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
                    )

    item['input'] = np.stack(img)
    item['point_cloud'] = PyntCloud.from_file(dataset_path+f'/geometry/{id}.ply').xyz
    
    parameters = read_csv(dataset_path+f'/parameters/{id}.csv', header=None, index_col=0)

    item['parameters_target_full'] = np.array(parameters.to_numpy().flatten()).astype(np.float32)
    parameters_target = []
    for parameter in ppm_params_to_estimate:
        parameters_target.append(parameters.to_dict()[1][parameter])
    item['parameters_target'] = np.array(parameters_target).astype(np.float32)

    return item


data = return_data_given_id(DATAPATH, DATA_ID, DEPTH, ppm_params_to_estimate)

model = SwinTransformerV2(
        img_size=256,
        in_chans=50,
        num_classes=len_prediciton,
        window_size=8,
        depths = [2, 3, 2],
        num_heads = [32, 64, 128],
    )

checkpoint = torch.load(MODEL_PATH, map_location=torch.device('cpu'))
model.load_state_dict(checkpoint['model_state_dict'])
epoch = checkpoint['epoch']
loss = checkpoint['loss']

model.eval()
# import timm
# model = timm.create_model('swin_base_patch4_window7_224', pretrained=True)
# model.eval()

def reshape_transform(tensor, height=16, width=16):
    result = tensor.reshape(tensor.size(0),
                            height, width, tensor.size(2))

    # Bring the channels to the first dimension,
    # like in CNNs.
    result = result.transpose(2, 3).transpose(1, 2)
    return result

from pytorch_grad_cam import GradCAM, HiResCAM, ScoreCAM, GradCAMPlusPlus, AblationCAM, XGradCAM, EigenCAM, FullGrad
from pytorch_grad_cam.utils.model_targets import SoftmaxOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

target_layers = [model.layers[-1].blocks[-1].norm1]
input_tensor = torch.from_numpy(data['input']).unsqueeze(0)
# input_tensor = torch.zeros(1,3,224,224)

# Construct the CAM object once, and then re-use it on many images:
cam = GradCAM(model=model, target_layers=target_layers, use_cuda=False,reshape_transform=reshape_transform)

targets = None
grayscale_cam = cam(input_tensor=input_tensor, targets=targets)

grayscale_cam = grayscale_cam[0, :]
visualization = show_cam_on_image(input_tensor[0,0].unsqueeze(2).repeat(1,1,3).numpy(), grayscale_cam)

import matplotlib.pyplot as plt
plt.imshow(visualization)
plt.show()