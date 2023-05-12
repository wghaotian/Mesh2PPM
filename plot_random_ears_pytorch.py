from src.utils import load_config, initialize_model
import os
import numpy as np
import torch
from src.blender_helpers import Ear
import cv2
import pandas as pd
from tqdm import tqdm

# import hausdorff from scipy.spatial
from scipy.spatial.distance import directed_hausdorff
from src.math_helpers import hausdorff_dist


data_dir = 'D:/git/Mesh2PPM/data/S2_V4_P4/test'

# ResNet
config = load_config('D:/owncloud/SONICOM/Events (public)/2023/20230905 Forum Acusticum/Mesh2PPM Pausch Perfler Holighaus Majdak/proceedings_paper/models/ResNet_S2_V4_D2_P4_wd0')
checkpoint = torch.load('D:/owncloud/SONICOM/Events (public)/2023/20230905 Forum Acusticum/Mesh2PPM Pausch Perfler Holighaus Majdak/proceedings_paper/models/ResNet_S2_V4_D2_P4_wd0/model_weights/checkpoint-513.pth', map_location=torch.device('cpu'))
export_dir = 'D:/owncloud/SONICOM/Events (public)/2023/20230905 Forum Acusticum/Mesh2PPM Pausch Perfler Holighaus Majdak/proceedings_paper/models/ResNet_S2_V4_D2_P4_wd0/test_results'

# Swin Transformer
# config = load_config('D:/owncloud/SONICOM/Events (public)/2023/20230905 Forum Acusticum/Mesh2PPM Pausch Perfler Holighaus Majdak/proceedings_paper/models/Swin-XT_S2_V4_D2_P4_wd0')
# checkpoint = torch.load('D:/owncloud/SONICOM/Events (public)/2023/20230905 Forum Acusticum/Mesh2PPM Pausch Perfler Holighaus Majdak/proceedings_paper/models/Swin-XT_S2_V4_D2_P4_wd0/model_weights/checkpoint-429.pth', map_location=torch.device('cpu'))
# export_dir = 'D:/owncloud/SONICOM/Events (public)/2023/20230905 Forum Acusticum/Mesh2PPM Pausch Perfler Holighaus Majdak/proceedings_paper/models/Swin-XT_S2_V4_D2_P4_wd0/test_results'


model, _ = initialize_model('cpu', config, False)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# load standard parameters as dictionalry
from pandas import read_csv

default_params = read_csv('D:/git/Mesh2PPM/resources/PPM_params_default_v1.csv', index_col=0, header=None).to_dict()[1]
default_params_val = list(default_params.values())

# extract indices containing Location parameters only
location_params = [i for i, s in enumerate(default_params.keys()) if 'Location' in s and s not in ['Location_Size-Bendy_X', 'Location_Size-Bendy_Y', 'Location_Size-Bendy_Z']]

ground_truth_list_of_dicts = []
prediction_list_of_dicts = []
hausdorff_dist_dir1_list_of_dicts = []
hausdorff_dist_dir2_list_of_dicts = []

for file in tqdm( os.listdir(data_dir+'/img') ):
    img_file = np.load(os.path.join(f'{data_dir}/img', file))
    # divide by 255 to get values between 0 and 1
    img_file = (img_file).astype(np.float32) / 255.0
    depth_file = np.load(os.path.join(f'{data_dir}/depth', file.replace('img_','depth_')))
    depth_file = (depth_file).astype(np.float32) / 255.0

    x = torch.tensor(np.concatenate([img_file, depth_file])[np.newaxis,...])
    pred = model(x)

    pred_all = default_params_val

    
    for i,location_i in enumerate(location_params):
        pred_all[location_i] = pred[0,i].item()

    # convert pred_all to dictionary
    pred_all = dict(zip(default_params.keys(), pred_all))
    pred_export = pred_all
    pred_export['id'] = file[4:-4]
    pred_export['path'] = data_dir
    prediction_list_of_dicts.append(pred_export)

    ear = Ear()
    ear.set_ppm_params(pred_all)
    pred_mesh = ear.get_pc()


    # img_path, _ = ear.render(256)
    # img = cv2.imread(img_path)
    # cv2.imshow('img', img)

    ear = Ear()

    ppm_params_gt = np.load(os.path.join(f'{data_dir}/ppm_params', file.replace('img_','ppm_params_')))
    ppm_params_gt = ppm_params_gt.astype(np.float32)
    ppm_params_gt = dict(zip(default_params.keys(), ppm_params_gt))
    gt_export = ppm_params_gt
    gt_export['id'] = file[4:-4]
    gt_export['path'] = data_dir
    ground_truth_list_of_dicts.append(gt_export)

    ear.set_ppm_params(ppm_params_gt)

    target_mesh = ear.get_pc()

    # img_path, _ = ear.render(256)
    # img2 = cv2.imread(img_path)

    # calculate Hausdorff distance
    # dist = max(directed_hausdorff(pred_mesh, target_mesh)[0], directed_hausdorff(target_mesh, pred_mesh)[0])
    dist_own1 = hausdorff_dist(pred_mesh, target_mesh,'point')
    dist_own2 = hausdorff_dist(target_mesh, pred_mesh, 'point')
    # dist_own = max(dist_own1.max(), dist_own2.max())

    dist1_export = {
        'id': file[4:-4],
        'path': data_dir,
        'hausdorff_max': float(dist_own1.max()),
        'hausdorff_mean': float(dist_own1.mean()),
        'hausdorff_min': float(dist_own1.min()),
        'hausdorff_median': float(dist_own1.median())
    }
    hausdorff_dist_dir1_list_of_dicts.append(dist1_export)

    dist2_export = {
        'id': file[4:-4],
        'path': data_dir,
        'hausdorff_max': float(dist_own2.max().numpy()),
        'hausdorff_mean': float(dist_own2.mean()),
        'hausdorff_min': float(dist_own2.min()),
        'hausdorff_median': float(dist_own2.median())
    }
    hausdorff_dist_dir2_list_of_dicts.append(dist2_export)

    # print(dist)
    # print(dist_own)


    # create side-by-side image
    # img_both = np.concatenate([img, img2], axis=1)

    # cv2.imshow('img', img_both)


ground_truth_df = pd.DataFrame(ground_truth_list_of_dicts)
prediction_df = pd.DataFrame(prediction_list_of_dicts)

ground_truth_df.to_csv(os.path.join(export_dir, 'ground_truth.csv'))
prediction_df.to_csv(os.path.join(export_dir, 'inference_results.csv'))

hausdorff_dist_dir1_df = pd.DataFrame(hausdorff_dist_dir1_list_of_dicts)
hausdorff_dist_dir2_df = pd.DataFrame(hausdorff_dist_dir2_list_of_dicts)

hausdorff_dist_dir1_df.to_csv(os.path.join(export_dir, 'hausdorff_distances_direction_1.csv'))
hausdorff_dist_dir2_df.to_csv(os.path.join(export_dir, 'hausdorff_distances_direction_2.csv'))