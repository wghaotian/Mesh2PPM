# %%
import os.path, sys
sys.path.append(os.path.join(os.path.dirname(os.path.realpath(__file__)), os.pardir))

from src.blender_helpers import Ear
from src.math_helpers import hausdorff_dist
from pandas import read_csv
import pandas as pd
import numpy as np
from tqdm import tqdm

# result_dir = os.path.dirname(__file__).replace("\\","/")+'/../models/ResNet_S2_V4_D2_P4_wd0/test_results/'
result_dir = 'D:\git\Mesh2PPM\export_test'


# %%
inference_results = read_csv(result_dir + 'inference_results.csv', index_col=0)
ground_truth = pd.DataFrame(columns=inference_results.columns)

hausdorff_distances_dir1 = pd.DataFrame()
hausdorff_distances_dir1['id'] = np.nan
hausdorff_distances_dir1['path'] = np.nan
hausdorff_distances_dir1['hausdorff_max'] = np.nan
hausdorff_distances_dir1['hausdorff_min'] = np.nan
hausdorff_distances_dir1['hausdorff_median'] = np.nan
hausdorff_distances_dir1['hausdorff_mean'] = np.nan

hausdorff_distances_dir2 = hausdorff_distances_dir1.copy()

ppm_params_names = read_csv('D:/git/Mesh2PPM/resources/PPM_params_default_v1.csv', index_col=0, header=None).index.values

# %%
ear = Ear()
for i, result in tqdm(inference_results.iterrows()):
    result_id = result['id']
    result_path = result['path']
    result.pop('id')
    result.pop('path')
    ear.set_ppm_params(result.to_dict())
    p = ear.get_pc()
    result_id = result_id[4:]
    result_point_cloud = np.load(f'{result_path}/test/pt_clouds/point_cloud_{result_id}.npy')
    
    hs_dist1 = hausdorff_dist(p, result_point_cloud, htype='point').numpy()
    hausdorff_distances_dir1.loc[i, 'id'] = result_id
    hausdorff_distances_dir1.loc[i, 'path'] = result_path
    hausdorff_distances_dir1.loc[i, 'hausdorff_max'] = np.max(hs_dist1)
    hausdorff_distances_dir1.loc[i, 'hausdorff_min'] = np.min(hs_dist1)
    hausdorff_distances_dir1.loc[i, 'hausdorff_median'] = np.median(hs_dist1)
    hausdorff_distances_dir1.loc[i, 'hausdorff_mean'] = np.mean(hs_dist1)

    hs_dist2 = hausdorff_dist(result_point_cloud,p, htype='point').numpy()
    hausdorff_distances_dir2.loc[i, 'id'] = result_id
    hausdorff_distances_dir2.loc[i, 'path'] = result_path
    hausdorff_distances_dir2.loc[i, 'hausdorff_max'] = np.max(hs_dist2)
    hausdorff_distances_dir2.loc[i, 'hausdorff_min'] = np.min(hs_dist2)
    hausdorff_distances_dir2.loc[i, 'hausdorff_median'] = np.median(hs_dist2)
    hausdorff_distances_dir2.loc[i, 'hausdorff_mean'] = np.mean(hs_dist2)


    ground_truth.loc[i, 'id'] = result_id
    ground_truth.loc[i, 'path'] = result_path

    parameters_ground_truth = np.load(f'{result_path}/test/ppm_params/ppm_params_{result_id}.npy')
    for j, parameter_name in enumerate(ppm_params_names):
        ground_truth.loc[i, parameter_name] = parameters_ground_truth[j]


ground_truth.to_csv(f'{result_dir}/ground_truth.csv') 
hausdorff_distances_dir1.to_csv(f'{result_dir}/hausdorff_distances_direction_1.csv')
hausdorff_distances_dir2.to_csv(f'{result_dir}/hausdorff_distances_direction_2.csv')
