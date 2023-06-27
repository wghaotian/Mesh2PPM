import torch
import glob
import os
import numpy as np
from tqdm import tqdm
from pandas import read_csv
import pandas as pd
import argparse

from ppm import PPM
from ppm.math_helpers import minimal_distances, jaccard_similarity

from src.swin_transformer_v2 import SwinTransformerV2
from src.res_net import ResNet
from src.ppm_helpers import map_output_to_ppm_dict
from src.dataset import Mesh2PPMDataset, Mesh2PPMDataset_deprecated

def main(args):

    TEST_DATASET = args.dataset
    MODEL_PATH = args.model
    VALIDATION_EXPORT_PATH = args.validation_export_path
    DEPTH = args.depth
    PARAMETERS_TO_ESTIMATE = args.parameters_to_estimate
    MODEL_ARCHITECTURE = args.model_architecture
    DATATSET_TYPE = args.dataset_type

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

    if MODEL_ARCHITECTURE == 'SwinTransformer':
        model = SwinTransformerV2(
            img_size=256,
            in_chans=50 if DEPTH else 25,
            num_classes=len_model_prediction,
            window_size=8,
            depths = [2, 3, 2],
            num_heads = [32, 64, 128],
        )
    elif MODEL_ARCHITECTURE == 'ResNet':
        model = ResNet(
            num_classes=len_model_prediction,
            in_channels=50 if DEPTH else 25,
            out_channels=32,
        )
    else:
        raise ValueError(f'Unknown model architecture: {MODEL_ARCHITECTURE}')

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
    hausdorff_direction_one_list_of_dicts = []
    hausdorff_direction_two_list_of_dicts = []
    jaccard_similarity_list_of_dicts = []
    dice_coefficient_list_of_dicts = []

    if DATATSET_TYPE == 'deprecated':
        test_dataset = Mesh2PPMDataset_deprecated(
            dataset_dir=TEST_DATASET,
            ppm_params_to_estimate_idx=[ppm_params_labels_full.index(x) for x in ppm_params_to_estimate],
            depth=DEPTH,
            return_point_cloud=True,
            return_id=True)
    else:
        test_dataset = Mesh2PPMDataset(
            dataset_dir=TEST_DATASET,
            ppm_params_to_estimate=ppm_params_to_estimate,
            depth=DEPTH,
            return_point_cloud=True,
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
    for batch in tqdm(test_loader):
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
    for ground_truth_point_cloud, prediction, file_id in tqdm(zip(ground_truth_point_clouds, prediction_list_of_dicts, file_ids)):


        distandce_one = minimal_distances(ppm_prediction, ground_truth_point_cloud)
        hausdorff_direction_one_list_of_dicts.append({
            'id': file_id,
            'path': TEST_DATASET,
            'hausdorff_max': np.max(distandce_one),
            'hausdorff_mean': np.mean(distandce_one),
            'hausdorff_min': np.min(distandce_one),
            'hausdorff_median': np.median(distandce_one)
        })

        distandce_two = minimal_distances(ground_truth_point_cloud, ppm_prediction)
        hausdorff_direction_two_list_of_dicts.append({
            'id': file_id,
            'path': TEST_DATASET,
            'hausdorff_max': np.max(distandce_two),
            'hausdorff_mean': np.mean(distandce_two),
            'hausdorff_min': np.min(distandce_two),
            'hausdorff_median': np.median(distandce_two)
        })

        jaccard = jaccard_similarity(ground_truth_point_cloud, ppm_prediction, resolution_x, resolution_y, resolution_z)
        jaccard_similarity_list_of_dicts.append({
            'id': file_id,
            'path': TEST_DATASET,
            'jaccard_similarity': jaccard
        })

        dice_coefficient_list_of_dicts.append({
            'id': file_id,
            'path': TEST_DATASET,
            'dice_coefficient': 2 * jaccard / (1 + jaccard)
        })



    ground_truth_df = pd.DataFrame(ground_truth_list_of_dicts)
    prediction_df = pd.DataFrame(prediction_list_of_dicts)

    ground_truth_df.to_csv(os.path.join(VALIDATION_EXPORT_PATH, 'ground_truth.csv'))
    prediction_df.to_csv(os.path.join(VALIDATION_EXPORT_PATH, 'inference_results.csv'))

    hausdorff_direction_one_df = pd.DataFrame(hausdorff_direction_one_list_of_dicts)
    hausdorff_direction_two_df = pd.DataFrame(hausdorff_direction_two_list_of_dicts)

    hausdorff_direction_one_df.to_csv(os.path.join(VALIDATION_EXPORT_PATH, 'hausdorff_distances_direction_1.csv'))
    hausdorff_direction_two_df.to_csv(os.path.join(VALIDATION_EXPORT_PATH, 'hausdorff_distances_direction_2.csv'))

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
    parser.add_argument('--model_architecture', type=str, default='SwinTransformer', help='Model architecture (SwinTransformer or ResNet)')
    parser.add_argument('--dataset_type', type=str, default='', help='Deprecated if old dataset is used')

    main(parser.parse_args())
