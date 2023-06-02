import torch
import glob
import os
import numpy as np
from tqdm import tqdm
from pandas import read_csv
import pandas as pd
import argparse

from ppm import PPM
from ppm.math_helpers import minimal_distances

from src.model import SwinTransformerV2
from src.math_helpers import get_quaternion_from_rotation_matrix, compute_rotation_matrix_from_ortho6d

def main(args):

    TEST_DATASET = args.dataset
    MODEL_PATH = args.model
    VALIDATION_EXPORT_PATH = args.validation_export_path

    model = SwinTransformerV2(
            img_size=256,
            in_chans=50,
            num_classes=189,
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

    ppm_params_labels_full = [item[0] for item in read_csv('resources/PPM_params_default_v1.csv', header=None).values]
    ppm_params_location = [item[0] for item in read_csv('resources/PPM_params_location.csv', header=None).values]
    ppm_params_location_index = [ppm_params_labels_full.index(item) for item in ppm_params_location]
    ppm_params_rotation = [item[0] for item in read_csv('resources/PPM_params_rotation.csv', header=None).values]
    ppm_params_rotation_index = [ppm_params_labels_full.index(item) for item in ppm_params_rotation]
    ppm_params_scale = [item[0] for item in read_csv('resources/PPM_params_scale.csv', header=None).values]
    ppm_params_scale_index = [ppm_params_labels_full.index(item) for item in ppm_params_scale]
    ppm_params_shape_keys = [item[0] for item in read_csv('resources/PPM_params_shape_keys.csv', header=None).values]
    ppm_params_shape_keys_index = [ppm_params_labels_full.index(item) for item in ppm_params_shape_keys]


    ground_truth_list_of_dicts = []
    prediction_list_of_dicts = []
    hausdorff_direction_one_list_of_dicts = []
    hausdorff_direction_two_list_of_dicts = []

    for file_id in tqdm([file[-40:-4] for file in glob.glob(f'{TEST_DATASET}/ppm_params/*npy')]):
        ground_truth = np.load(f'{TEST_DATASET}/ppm_params/ppm_params_{file_id}.npy')
        ground_truth_point_cloud = np.load(f'{TEST_DATASET}/pt_clouds/point_cloud_{file_id}.npy')

        img = torch.tensor(np.load(f'{TEST_DATASET}/img/img_{file_id}.npy').astype(np.float32) / 255.0)
        img_depth = torch.tensor(np.load(f'{TEST_DATASET}/depth/depth_{file_id}.npy').astype(np.float32) / 255.0)

        with torch.no_grad():
            prediction = model(torch.cat([img, img_depth], dim=0)[np.newaxis, ...])

        predicition_export = ground_truth.copy()
        predicition_export[ppm_params_rotation_index] = get_quaternion_from_rotation_matrix(compute_rotation_matrix_from_ortho6d(prediction[...,:108].view(prediction.shape[0],-1,6))).view(prediction.shape[0],-1)
        predicition_export[ppm_params_shape_keys_index] = prediction[...,108:126]
        predicition_export[ppm_params_scale_index] = prediction[...,126:135]
        predicition_export[ppm_params_location_index] = prediction[...,135:]

        predicition_export = dict(zip(ppm_params_labels_full, predicition_export))
        ppm_prediction = PPM(from_dict=predicition_export)

        predicition_export['id'] = file_id
        predicition_export['path'] = TEST_DATASET
        prediction_list_of_dicts.append(predicition_export)

        ground_truth_export = dict(zip(ppm_params_labels_full, ground_truth))
        ground_truth_export['id'] = file_id
        ground_truth_export['path'] = TEST_DATASET
        ground_truth_list_of_dicts.append(ground_truth_export)

        distandce_one = minimal_distances(ppm_prediction, ground_truth_point_cloud)
        distandce_one_export = {
            'id': file_id,
            'path': TEST_DATASET,
            'hausdorff_max': np.max(distandce_one),
            'hausdorff_mean': np.mean(distandce_one),
            'hausdorff_min': np.min(distandce_one),
            'hausdorff_median': np.median(distandce_one)
        }
        hausdorff_direction_one_list_of_dicts.append(distandce_one_export)

        distandce_two = minimal_distances(ground_truth_point_cloud, ppm_prediction)
        distandce_two_export = {
            'id': file_id,
            'path': TEST_DATASET,
            'hausdorff_max': np.max(distandce_two),
            'hausdorff_mean': np.mean(distandce_two),
            'hausdorff_min': np.min(distandce_two),
            'hausdorff_median': np.median(distandce_two)
        }
        hausdorff_direction_two_list_of_dicts.append(distandce_two_export)

    ground_truth_df = pd.DataFrame(ground_truth_list_of_dicts)
    prediction_df = pd.DataFrame(prediction_list_of_dicts)

    ground_truth_df.to_csv(os.path.join(VALIDATION_EXPORT_PATH, 'ground_truth.csv'))
    prediction_df.to_csv(os.path.join(VALIDATION_EXPORT_PATH, 'inference_results.csv'))

    hausdorff_direction_one_df = pd.DataFrame(hausdorff_direction_one_list_of_dicts)
    hausdorff_direction_two_df = pd.DataFrame(hausdorff_direction_two_list_of_dicts)

    hausdorff_direction_one_df.to_csv(os.path.join(VALIDATION_EXPORT_PATH, 'hausdorff_distances_direction_1.csv'))
    hausdorff_direction_two_df.to_csv(os.path.join(VALIDATION_EXPORT_PATH, 'hausdorff_distances_direction_2.csv'))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, required=True)
    parser.add_argument('--model', type=str, required=True)
    parser.add_argument('--validation_export_path', type=str, required=True)

    main(parser.parse_args())
