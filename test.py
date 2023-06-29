import torch
import os
import numpy as np
from pandas import read_csv
import pandas as pd
import argparse
from joblib import Parallel, delayed

from ppm import PPM

from src.swin_transformer_v2 import SwinTransformerV2
from src.ppm_helpers import map_output_to_ppm_dict
from src.dataset import Mesh2PPMDataset

def jaccard_similarity(P_points, Q_points, resolution_xx, resolution_yy, resolution_zz) -> np.float32:

    x_min = min(min(P_points[:, 0]), min(Q_points[:, 0])); x_max = max(max(P_points[:, 0]), max(Q_points[:, 0]))
    y_min = min(min(P_points[:, 1]), min(Q_points[:, 1])); y_max = max(max(P_points[:, 1]), max(Q_points[:, 1]))
    z_min = min(min(P_points[:, 2]), min(Q_points[:, 2])); z_max = max(max(P_points[:, 2]), max(Q_points[:, 2]))

    xx = np.linspace(x_min+.25, x_max-.25, resolution_xx) 
    yy = np.linspace(y_min+.25, y_max-.25, resolution_yy)
    zz = np.linspace(z_min+.25, z_max-.25, resolution_zz)

    grid_points = np.zeros((resolution_xx*resolution_yy*resolution_zz, 11))
    offset = 0

    for z_idx in range(len(zz)):
        for y_idx in range(len(yy)):
            for x_idx in range(len(xx)):
                grid_points[x_idx+offset,...] = np.array([xx[x_idx], yy[y_idx], zz[z_idx],  0, 1, 0, 0, 0, 1, 0, 0])
            offset += len(xx)

    for i in range(len(grid_points)):
        dist_to_nearest_p = np.sqrt(np.min(np.sum( (grid_points[i,:3] - P_points)**2, axis=1)))
        dist_to_nearest_q = np.sqrt(np.min(np.sum( (grid_points[i,:3] - Q_points)**2, axis=1)))

        if dist_to_nearest_p <= 0.6:
            grid_points[i, 3:7] = np.array([1, 0, 1, 0])

        if dist_to_nearest_q <= 0.6:
            grid_points[i, 7:] = np.array([1, 0, 1, 0])

    return np.sum(np.logical_and(grid_points[:, 3], grid_points[:, 7])) / (np.sum(np.logical_or(grid_points[:, 3], grid_points[:, 7])) + np.finfo(np.float32).eps)

def minimal_distances(P_points, Q_points) -> np.array:

    dist = np.zeros(P_points.shape[0], dtype=np.float32)
    for idx_pred in range(dist.shape[0]):
        dist[idx_pred] = np.min(np.sum((P_points[idx_pred, :] - Q_points)**2, axis=1))

    return np.sqrt(dist)

def main(args):

    TEST_DATASET = args.dataset
    MODEL_PATH = args.model
    VALIDATION_EXPORT_PATH = args.validation_export_path
    DEPTH = args.depth
    PARAMETERS_TO_ESTIMATE = args.parameters_to_estimate
    NUM_CAM_VIEWS = args.num_cam_views

    if PARAMETERS_TO_ESTIMATE == 'all':
        ppm_params_to_estimate = [item[0] for item in read_csv('resources/PPM_params_all.csv', header=None).values]
    elif PARAMETERS_TO_ESTIMATE == 'location':
        ppm_params_to_estimate = [item[0] for item in read_csv('resources/PPM_params_location.csv', header=None).values]
    elif PARAMETERS_TO_ESTIMATE == 'rotation':
        ppm_params_to_estimate = [item[0] for item in read_csv('resources/PPM_params_rotation.csv', header=None).values]
    elif PARAMETERS_TO_ESTIMATE == 'scale':
        ppm_params_to_estimate = [item[0] for item in read_csv('resources/PPM_params_scale.csv', header=None).values]
    elif PARAMETERS_TO_ESTIMATE == 'shape_keys':
        ppm_params_to_estimate = [item[0] for item in read_csv('resources/PPM_params_shape_keys.csv', header=None).values]
    elif PARAMETERS_TO_ESTIMATE == 'location_rotation':
        ppm_params_to_estimate = [item[0] for item in read_csv('resources/PPM_params_location.csv', header=None).values]
        ppm_params_to_estimate += [item[0] for item in read_csv('resources/PPM_params_rotation.csv', header=None).values]

    ppm_params_labels_full = [item[0] for item in read_csv('resources/PPM_params_default_v1.csv', header=None).values]
    ppm_params_location = [item[0] for item in read_csv('resources/PPM_params_location.csv', header=None).values]
    ppm_params_rotation = [item[0] for item in read_csv('resources/PPM_params_rotation.csv', header=None).values]
    ppm_params_scale = [item[0] for item in read_csv('resources/PPM_params_scale.csv', header=None).values]
    ppm_params_shape_keys = [item[0] for item in read_csv('resources/PPM_params_shape_keys.csv', header=None).values]

    len_model_prediction = len(ppm_params_to_estimate) + len(ppm_params_rotation)//2 if 'rotation' in PARAMETERS_TO_ESTIMATE or PARAMETERS_TO_ESTIMATE == 'all' else len(ppm_params_to_estimate)

    model = SwinTransformerV2(
        img_size=256,
        in_chans=2*NUM_CAM_VIEWS if DEPTH else NUM_CAM_VIEWS,
        num_classes=len_model_prediction,
        window_size=8,
        depths = [2, 3, 2],
        num_heads = [32, 64, 128],
    )

    checkpoint = torch.load(MODEL_PATH, map_location=torch.device('cpu'))
    model.load_state_dict(checkpoint['model_state_dict'])
    epoch = checkpoint['epoch']
    loss = checkpoint['loss']

    model.eval()

    print(f'Starting eval on epoch {epoch} with loss {loss} for model found at {MODEL_PATH}')

    if PARAMETERS_TO_ESTIMATE == 'all':
        ppm_params_to_estimate = [item[0] for item in read_csv('resources/PPM_params_all.csv', header=None).values]
    elif PARAMETERS_TO_ESTIMATE == 'location':
        ppm_params_to_estimate = [item[0] for item in read_csv('resources/PPM_params_location.csv', header=None).values]
    elif PARAMETERS_TO_ESTIMATE == 'rotation':
        ppm_params_to_estimate = [item[0] for item in read_csv('resources/PPM_params_rotation.csv', header=None).values]
    elif PARAMETERS_TO_ESTIMATE == 'scale':
        ppm_params_to_estimate = [item[0] for item in read_csv('resources/PPM_params_scale.csv', header=None).values]
    elif PARAMETERS_TO_ESTIMATE == 'shape_keys':
        ppm_params_to_estimate = [item[0] for item in read_csv('resources/PPM_params_shape_keys.csv', header=None).values]
    elif PARAMETERS_TO_ESTIMATE == 'location_rotation':
        ppm_params_to_estimate = [item[0] for item in read_csv('resources/PPM_params_location.csv', header=None).values]
        ppm_params_to_estimate += [item[0] for item in read_csv('resources/PPM_params_rotation.csv', header=None).values]

    ppm_params_labels_full = [item[0] for item in read_csv('resources/PPM_params_default_v1.csv', header=None).values]
    ppm_params_location = [item[0] for item in read_csv('resources/PPM_params_location.csv', header=None).values]
    ppm_params_rotation = [item[0] for item in read_csv('resources/PPM_params_rotation.csv', header=None).values]
    ppm_params_scale = [item[0] for item in read_csv('resources/PPM_params_scale.csv', header=None).values]
    ppm_params_shape_keys = [item[0] for item in read_csv('resources/PPM_params_shape_keys.csv', header=None).values]

    ppm_params_rotation_index = [ppm_params_labels_full.index(x) for x in ppm_params_rotation] if ppm_params_rotation is not None else None
    ppm_params_shape_keys_index = [ppm_params_labels_full.index(x) for x in ppm_params_shape_keys] if ppm_params_shape_keys is not None else None
    ppm_params_scale_index = [ppm_params_labels_full.index(x) for x in ppm_params_scale] if ppm_params_scale is not None else None
    ppm_params_location_index = [ppm_params_labels_full.index(x) for x in ppm_params_location] if ppm_params_location is not None else None

    ground_truth_list_of_dicts = []
    prediction_list_of_dicts = []

    test_dataset = Mesh2PPMDataset(
        dataset_dir=TEST_DATASET,
        ppm_params_to_estimate=ppm_params_to_estimate,
        depth=DEPTH,
        return_point_cloud=True,
        num_cam_views=NUM_CAM_VIEWS,
        return_id=True)
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False)
    
    file_ids = []
    ground_truth_point_clouds = []
    ppm_prediction_clouds = []

    resolution_x = 0
    resolution_y = 0
    resolution_z = 0

    print('Starting inference loop')
    for batch in test_loader:
        ground_truth = batch['parameters_target_full'][0]
        ground_truth_point_cloud = batch['point_cloud'][0].numpy()
        file_id = batch['id'][0]

        with torch.no_grad():
            prediction = model(batch['input'])[0]

        predicition_export = map_output_to_ppm_dict(
            prediction=prediction,
            ground_truth=ground_truth,
            ppm_params_rotation_index=ppm_params_rotation_index if 'rotation' in PARAMETERS_TO_ESTIMATE or 'all' in PARAMETERS_TO_ESTIMATE else None,
            ppm_params_shape_keys_index=ppm_params_shape_keys_index if 'shape_keys' in PARAMETERS_TO_ESTIMATE or 'all' in PARAMETERS_TO_ESTIMATE else None,
            ppm_params_scale_index=ppm_params_scale_index if 'scale' in PARAMETERS_TO_ESTIMATE or 'all' in PARAMETERS_TO_ESTIMATE else None,
            ppm_params_location_index=ppm_params_location_index if 'location' in PARAMETERS_TO_ESTIMATE or 'all' in PARAMETERS_TO_ESTIMATE else None,
            ppm_params_labels_full=ppm_params_labels_full,
        )
        
        ppm_prediction = PPM(from_dict=predicition_export)
        ppm_prediction_point_cloud = ppm_prediction.points

        predicition_export['id'] = file_id
        predicition_export['path'] = TEST_DATASET
        prediction_list_of_dicts.append(predicition_export)

        ground_truth_export = dict(zip(ppm_params_labels_full, [float(i) for i in list(ground_truth)]))
        ground_truth_export['id'] = batch['id'][0]
        ground_truth_export['path'] = TEST_DATASET
        ground_truth_list_of_dicts.append(ground_truth_export)

        file_ids.append(file_id)
        ground_truth_point_clouds.append(ground_truth_point_cloud)
        ppm_prediction_clouds.append(ppm_prediction_point_cloud)

        x_min = min(min(ground_truth_point_cloud[:, 0]), min(ppm_prediction_point_cloud[:, 0])); x_max = max(max(ground_truth_point_cloud[:, 0]), max(ppm_prediction_point_cloud[:, 0]))
        y_min = min(min(ground_truth_point_cloud[:, 1]), min(ppm_prediction_point_cloud[:, 1])); y_max = max(max(ground_truth_point_cloud[:, 1]), max(ppm_prediction_point_cloud[:, 1]))
        z_min = min(min(ground_truth_point_cloud[:, 2]), min(ppm_prediction_point_cloud[:, 2])); z_max = max(max(ground_truth_point_cloud[:, 2]), max(ppm_prediction_point_cloud[:, 2]))

        if int(x_max - x_min) > resolution_x:
            resolution_x = int(x_max - x_min)
        if int(y_max - y_min) > resolution_y:
            resolution_y = int(y_max - y_min)
        if int(z_max - z_min) > resolution_z:
            resolution_z = int(z_max - z_min)       


    print('Starting evaluation loop')
    def test_loop(ground_truth_point_cloud, prediction_point_cloud, file_id, resolution_x, resolution_y, resolution_z, path):    
        distandce_one = minimal_distances(prediction_point_cloud, ground_truth_point_cloud)
        minimal_distances_direction_one_list_of_dict = {
            'id': file_id,
            'path': path,
            'minimal_distances_max': np.max(distandce_one),
            'minimal_distances_mean': np.mean(distandce_one),
            'minimal_distances_min': np.min(distandce_one),
            'minimal_distances_median': np.median(distandce_one),
            'minimal_distances_0_95_quantile': np.quantile(distandce_one, 0.95),
        }

        distandce_two = minimal_distances(ground_truth_point_cloud, prediction_point_cloud)
        minimal_distances_direction_two_list_of_dict = {
            'id': file_id,
            'path': path,
            'minimal_distances_max': np.max(distandce_two),
            'minimal_distances_mean': np.mean(distandce_two),
            'minimal_distances_min': np.min(distandce_two),
            'minimal_distances_median': np.median(distandce_two),
            'minimal_distances_0_95_quantile': np.quantile(distandce_two, 0.95),
        }

        jaccard = jaccard_similarity(ground_truth_point_cloud, prediction_point_cloud, resolution_x, resolution_y, resolution_z)
        jaccard_similarity_list_of_dict = {
            'id': file_id,
            'path': path,
            'jaccard_similarity': jaccard
        }

        dice_coefficient_list_of_dict = {
            'id': file_id,
            'path': path,
            'dice_coefficient': 2 * jaccard / (1 + jaccard)
        }

        return minimal_distances_direction_one_list_of_dict, minimal_distances_direction_two_list_of_dict, jaccard_similarity_list_of_dict, dice_coefficient_list_of_dict

    results = Parallel(n_jobs=-1)(delayed(test_loop)(ground_truth_point_clouds[i], ppm_prediction_clouds[i], file_ids[i], resolution_x, resolution_y, resolution_z, TEST_DATASET) for i in range(len(ground_truth_point_clouds)))
    minimal_distances_direction_one_list_of_dicts, minimal_distances_direction_two_list_of_dicts, jaccard_similarity_list_of_dicts, dice_coefficient_list_of_dicts = zip(*results)
    
    ground_truth_df = pd.DataFrame(ground_truth_list_of_dicts)
    prediction_df = pd.DataFrame(prediction_list_of_dicts)

    ground_truth_df.to_csv(os.path.join(VALIDATION_EXPORT_PATH, 'ground_truth.csv'))
    prediction_df.to_csv(os.path.join(VALIDATION_EXPORT_PATH, 'inference_results.csv'))

    minimal_distances_direction_one_df = pd.DataFrame(minimal_distances_direction_one_list_of_dicts)
    minimal_distances_direction_two_df = pd.DataFrame(minimal_distances_direction_two_list_of_dicts)

    minimal_distances_direction_one_df.to_csv(os.path.join(VALIDATION_EXPORT_PATH, 'minimal_distances_direction_1.csv'))
    minimal_distances_direction_two_df.to_csv(os.path.join(VALIDATION_EXPORT_PATH, 'minimal_distances_direction_2.csv'))

    jaccard_similarity_df = pd.DataFrame(jaccard_similarity_list_of_dicts)
    dice_coefficient_df = pd.DataFrame(dice_coefficient_list_of_dicts)

    jaccard_similarity_df.to_csv(os.path.join(VALIDATION_EXPORT_PATH, 'jaccard_similarity.csv'))
    dice_coefficient_df.to_csv(os.path.join(VALIDATION_EXPORT_PATH, 'dice_coefficient.csv'))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, required=True)
    parser.add_argument('--model', type=str, required=True)
    parser.add_argument('--validation_export_path', type=str, required=True)
    parser.add_argument('--depth', type=bool, default=True, help='Whether to use depth images')
    parser.add_argument('--parameters_to_estimate', type=str, default='all', help='Parameters to estimate')
    parser.add_argument('--num_cam_views', type=int, default=25, required=False, help='Number of camera views per PPM sample')

    main(parser.parse_args())
