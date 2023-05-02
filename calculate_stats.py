# %%
from src.blender_helpers import Ear
from src.math_helpers import hausdorff_dist
from pandas import read_csv
import pandas as pd
import numpy as np
from tqdm import tqdm

# %%
inference_results = read_csv('out.csv', index_col=0)
inference_results['hausdorff_max_dir1'] = np.nan
inference_results['hausdorff_min_dir1'] = np.nan
inference_results['hausdorff_median_dir1'] = np.nan
inference_results['hausdorff_mean_dir1'] = np.nan
inference_results['hausdorff_max_dir2'] = np.nan
inference_results['hausdorff_min_dir2'] = np.nan
inference_results['hausdorff_median_dir2'] = np.nan
inference_results['hausdorff_mean_dir2'] = np.nan
ground_truth = pd.DataFrame(columns=inference_results.columns)
# %%
ppm_params_names = read_csv('resources/PPM_params_default_v1.csv', index_col=0, header=None).index.values
ear = Ear()

for i, result in tqdm(inference_results.iterrows()):
    result_id = result['id']
    result_path = result['path']
    result.pop('id')
    result.pop('path')
    ear.set_ppm_params(result.to_dict())
    p = ear.get_pc()
    result_point_cloud = np.load(f'{result_path}/pt_clouds/point_cloud_{result_id}.npy')
    
    hs_dist1 = hausdorff_dist(p, result_point_cloud, htype='point').numpy()
    inference_results.loc[i, 'hausdorff_max_dir1'] = np.max(hs_dist1)
    inference_results.loc[i, 'hausdorff_min_dir1'] = np.min(hs_dist1)
    inference_results.loc[i, 'hausdorff_median_dir1'] = np.median(hs_dist1)
    inference_results.loc[i, 'hausdorff_mean_dir1'] = np.mean(hs_dist1)

    hs_dist2 = hausdorff_dist(result_point_cloud,p, htype='point').numpy()
    inference_results.loc[i, 'hausdorff_max_dir2'] = np.max(hs_dist2)
    inference_results.loc[i, 'hausdorff_min_dir2'] = np.min(hs_dist2)
    inference_results.loc[i, 'hausdorff_median_dir2'] = np.median(hs_dist2)
    inference_results.loc[i, 'hausdorff_mean_dir2'] = np.mean(hs_dist2)

    ground_truth.loc[i, 'id'] = result_id
    ground_truth.loc[i, 'path'] = result_path

    parameters_ground_truth = np.load(f'{result_path}/ppm_params/ppm_params_{result_id}.npy')
    for j, parameter_name in enumerate(ppm_params_names):
        ground_truth.loc[i, parameter_name] = parameters_ground_truth[j]
        
    ground_truth.loc[i, 'hausdorff_max_dir1'] = np.max(hs_dist1)
    ground_truth.loc[i, 'hausdorff_min_dir1'] = np.min(hs_dist1)
    ground_truth.loc[i, 'hausdorff_median_dir1'] = np.median(hs_dist1)
    ground_truth.loc[i, 'hausdorff_mean_dir1'] = np.mean(hs_dist1)

    ground_truth.loc[i, 'hausdorff_max_dir2'] = np.max(hs_dist2)
    ground_truth.loc[i, 'hausdorff_min_dir2'] = np.min(hs_dist2)
    ground_truth.loc[i, 'hausdorff_median_dir2'] = np.median(hs_dist2)
    ground_truth.loc[i, 'hausdorff_mean_dir2'] = np.mean(hs_dist2)

inference_results.to_csv('inference_results.csv')
ground_truth.to_csv('ground_truth.csv') 
# %%
inference_results = read_csv('inference_results.csv', index_col=0)
ground_truth = read_csv('ground_truth.csv', index_col=0)

# %%
