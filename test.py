import torch
import os
import numpy as np
from pandas import read_csv
import pandas as pd
import argparse
from joblib import Parallel, delayed

from BezierPPM import BezierPPM

from src.swin_transformer_v2 import SwinTransformerV2
from src.ppm_helpers import map_output_to_ppm_dict
from src.dataset import Mesh2PPMDataset

def minimal_distances(P_points, Q_points) -> np.array:

    dist = np.zeros(P_points.shape[0], dtype=np.float32)
    for idx_pred in range(dist.shape[0]):
        dist[idx_pred] = np.min(np.sum((P_points[idx_pred, :] - Q_points)**2, axis=1))

    return np.sqrt(dist)

def rmse_distance(P_points, Q_points) -> np.float32:
    return np.mean(np.sqrt(np.sum((P_points-Q_points)**2, axis=1)))

def main(args):

    TEST_DATASET = args.dataset
    MODEL_PATH = args.model
    VALIDATION_EXPORT_PATH = args.validation_export_path
    DEPTH = args.depth
    PARAMETERS_TO_ESTIMATE = args.parameters_to_estimate
    NUM_CAM_VIEWS = args.num_cam_views

    ppm_full = list(BezierPPM().get_parameter_dict().keys())
    if PARAMETERS_TO_ESTIMATE.lower() == 'all':
        ppm_params_to_estimate = [item for item in ppm_full]
    elif PARAMETERS_TO_ESTIMATE.lower() == 'all_local':
        ppm_params_to_estimate = [item for item in ppm_full if 'Parent' not in item]
    elif PARAMETERS_TO_ESTIMATE.lower() == 'location':
        ppm_params_to_estimate = [item for item in ppm_full if 'Location' in item and 'Parent' not in item]
    elif PARAMETERS_TO_ESTIMATE.lower() == 'rotation':
        ppm_params_to_estimate = [item for item in ppm_full if 'Rotation' in item and 'Parent' not in item]
    elif PARAMETERS_TO_ESTIMATE.lower() == 'scale':
        ppm_params_to_estimate = [item for item in ppm_full if 'Scale' in item and 'Parent' not in item]
    elif PARAMETERS_TO_ESTIMATE.lower() == 'shape_keys':
        ppm_params_to_estimate = [item for item in ppm_full if 'Shape_key' in item]
    else:
        raise Exception('Invalid parameter type. Must be one of: all, all_local, location, rotation, scale, shape_keys')

    if PARAMETERS_TO_ESTIMATE == 'all':
        ppm_params_location = [item for item in ppm_params_to_estimate if 'Location' in item]
        ppm_params_rotation = [item for item in ppm_params_to_estimate if 'Rotation' in item]
        ppm_params_scale = [item for item in ppm_params_to_estimate if 'Scale' in item]
        ppm_params_shape_keys = [item for item in ppm_params_to_estimate if 'Shape_key' in item]
    else:
        ppm_params_location = [item for item in ppm_full if 'Location' in item and 'Parent' not in item]
        ppm_params_rotation = [item for item in ppm_full if 'Rotation' in item and 'Parent' not in item]
        ppm_params_scale = [item for item in ppm_full if 'Scale' in item and 'Parent' not in item]
        ppm_params_shape_keys = [item for item in ppm_full if 'Shape_key' in item and 'Parent' not in item]

    len_model_prediction = len(ppm_params_to_estimate) + len(ppm_params_rotation)//2 if 'rotation' in PARAMETERS_TO_ESTIMATE or 'all' in PARAMETERS_TO_ESTIMATE else len(ppm_params_to_estimate)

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

    ppm_params_rotation_index = [ppm_full.index(x) for x in ppm_params_rotation] if ppm_params_rotation is not None else None
    ppm_params_shape_keys_index = [ppm_full.index(x) for x in ppm_params_shape_keys] if ppm_params_shape_keys is not None else None
    ppm_params_scale_index = [ppm_full.index(x) for x in ppm_params_scale] if ppm_params_scale is not None else None
    ppm_params_location_index = [ppm_full.index(x) for x in ppm_params_location] if ppm_params_location is not None else None

    ground_truth_list_of_dicts = []
    prediction_list_of_dicts = []

    test_dataset = Mesh2PPMDataset(
        dataset_dir=TEST_DATASET,
        ppm_params_to_estimate=ppm_params_to_estimate,
        depth=DEPTH,
        num_cam_views=NUM_CAM_VIEWS,
        return_id=True)

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False)

    file_ids = []
    ground_truth_point_clouds = []
    ppm_prediction_clouds = []

    print('Starting inference loop')
    for batch in test_loader:
        ground_truth = batch['parameters_target_full'][0]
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
            ppm_params_labels_full=ppm_full,
        )

        ppm_prediction = BezierPPM(from_dict=predicition_export)
        ppm_prediction_point_cloud = ppm_prediction.points

        predicition_export['id'] = file_id
        predicition_export['path'] = TEST_DATASET
        prediction_list_of_dicts.append(predicition_export)

        ground_truth_export = dict(zip(ppm_full, [float(i) for i in list(ground_truth)]))
        for parameter in test_dataset.location_parameters:
            ground_truth_export[parameter] = ground_truth_export[parameter] / 1000
        ppm_ground_truth = BezierPPM(from_dict=ground_truth_export)
        ground_truth_point_cloud = ppm_ground_truth.points

        ground_truth_export['id'] = batch['id'][0]
        ground_truth_export['path'] = TEST_DATASET
        ground_truth_list_of_dicts.append(ground_truth_export)

        file_ids.append(file_id)
        ground_truth_point_clouds.append(ground_truth_point_cloud)
        ppm_prediction_clouds.append(ppm_prediction_point_cloud)


    print('Starting evaluation loop')
    def test_loop(ground_truth_point_cloud, prediction_point_cloud, file_id, path):

        distandce_one = minimal_distances(prediction_point_cloud, ground_truth_point_cloud)
        distandce_two = minimal_distances(ground_truth_point_cloud, prediction_point_cloud)

        minimal_distances_direction_list_of_dict = {
            'id': file_id,
            'path': path,
            'minimal_distances_max_dir1': np.max(distandce_one),
            'minimal_distances_mean_dir1': np.mean(distandce_one),
            'minimal_distances_min_dir1': np.min(distandce_one),
            'minimal_distances_median_dir1': np.median(distandce_one),
            'minimal_distances_0_95_quantile_dir1': np.quantile(distandce_one, 0.95),
            'minimal_distances_max_dir2': np.max(distandce_two),
            'minimal_distances_mean_dir2': np.mean(distandce_two),
            'minimal_distances_min_dir2': np.min(distandce_two),
            'minimal_distances_median_dir2': np.median(distandce_two),
            'minimal_distances_0_95_quantile_dir2': np.quantile(distandce_two, 0.95),
            'minimal_distances_max': np.max([np.max(distandce_one), np.max(distandce_two)]),
            'minimal_distances_mean': np.max([np.mean(distandce_one), np.mean(distandce_two)]),
            'minimal_distances_min': np.max([np.min(distandce_one), np.min(distandce_two)]),
            'minimal_distances_median': np.max([np.median(distandce_one), np.median(distandce_two)]),
            'minimal_distances_0_95_quantile': np.max([np.quantile(distandce_one, 0.95), np.quantile(distandce_two, 0.95)]),
        }

        rmse = rmse_distance(prediction_point_cloud, ground_truth_point_cloud)

        rmse_list_of_dict = {
            'id': file_id,
            'path': path,
            'rmse': rmse,
        }

        return minimal_distances_direction_list_of_dict, rmse_list_of_dict

    results = Parallel(n_jobs=-1)(delayed(test_loop)(ground_truth_point_clouds[i], ppm_prediction_clouds[i], file_ids[i], TEST_DATASET) for i in range(len(ground_truth_point_clouds)))
    minimal_distances_direction_list_of_dict, rmse_list_of_dict = zip(*results)

    ground_truth_df = pd.DataFrame(ground_truth_list_of_dicts)
    prediction_df = pd.DataFrame(prediction_list_of_dicts)
    ground_truth_df.to_csv(os.path.join(VALIDATION_EXPORT_PATH, 'ground_truth.csv'))
    prediction_df.to_csv(os.path.join(VALIDATION_EXPORT_PATH, 'inference_results.csv'))

    minimal_distances_direction_df = pd.DataFrame(minimal_distances_direction_list_of_dict)
    minimal_distances_direction_df.to_csv(os.path.join(VALIDATION_EXPORT_PATH, 'minimal_distances_direction.csv'))

    rmse_df = pd.DataFrame(rmse_list_of_dict)
    rmse_df.to_csv(os.path.join(VALIDATION_EXPORT_PATH, 'rmse.csv'))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, required=True)
    parser.add_argument('--model', type=str, required=True)
    parser.add_argument('--validation_export_path', type=str, required=True)
    parser.add_argument('--depth', action=argparse.BooleanOptionalAction, help='Whether to use depth images')
    parser.add_argument('--parameters_to_estimate', type=str, default='all', help='Parameters to estimate')
    parser.add_argument('--num_cam_views', type=int, default=25, required=False, help='Number of camera views per PPM sample')

    main(parser.parse_args())
