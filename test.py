import torch
import os
import numpy as np
from pandas import read_csv
import pandas as pd
import argparse
from joblib import Parallel, delayed
import tqdm
import shutil
from scipy.spatial import KDTree
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from bezierppm import BezierPPM

from src.swin_transformer_v2 import SwinTransformerV2
from src.ppm_helpers import map_output_to_ppm_dict
from src.dataset import Mesh2PPMDataset
from src.losses import CombinedLoss, LocationLoss, ShapeKeysLoss, ScaleLoss, GeodesicLoss6D

def distances(P, Q) -> np.array:
    return np.sqrt(np.sum((P-Q)**2, axis=1))

def minimal_distances(P, Q) -> np.ndarray:
    """ Computes the minimal distances between two point clouds P and Q.
    P and Q can be of type PPM or np.ndarray.

    Parameters
    ----------
    P : PPM or np.ndarray
    Q : PPM or np.ndarray

    Returns
    -------
    np.ndarray
        Minimal distances between P and Q.
    """

    min_distances = np.zeros(P.shape[0], dtype=np.float32)
    for idx_pred in range(min_distances.shape[0]):
        min_distances[idx_pred] = np.min(np.sum((P[idx_pred, :] - Q)**2, axis=1))        

    return np.sqrt(min_distances)

def calculate_signed_distance_map(P, Q):
    """ Calculates the signed distance map between two point clouds P and Q.

    Parameters
    ----------
    P : PPM or np.ndarray
    Q : PPM or np.ndarray.

    Returns
    -------
    np.ndarray
        Signed distance map between P and Q.
    """
    
    tree = KDTree(Q)

    signed_distances = np.zeros(P.shape[0])
    for i, point in enumerate(P):
        dist, idx = tree.query(point)
        signed_distances[i] = np.dot(Q[idx] - point, point)

    return signed_distances

def calculate_completeness(signed_distances, threshold=1):
    """ Calculates the completeness of a point cloud.

    Parameters
    ----------
    signed_distances : np.ndarray
        Signed distances between two point clouds.
    threshold : int, optional
        Threshold for the completeness calculation. The default is 1.

    Returns
    -------
    completeness : float
        Completeness of the point cloud.
    """
    
    hist, bin_edges = np.histogram(signed_distances, bins=1000, density=True)
    cumulative_distance_histogram = np.cumsum(hist * np.diff(bin_edges))

    completeness = cumulative_distance_histogram[bin_edges[:-1] <= threshold][-1]

    return completeness

def main(args):

    TEST_DATASET = args.dataset
    MODEL_PATH = args.model_path
    MODEL_EPOCH = args.model_epoch
    MODEL_CONFIGURATION = args.model_configuration
    MODEL_HEAD_CONFIGURATION = args.model_head_configuration
    VALIDATION_EXPORT_PATH = args.validation_export_path
    DEPTH = args.depth
    PARAMETERS_TO_ESTIMATE = args.parameters_to_estimate
    NUM_CAM_VIEWS = args.num_cam_views
    WAY_TO_COMBINE_LOSS = args.way_to_combine_loss
    VAL_FREQ = args.val_freq

    ppm_full = list(BezierPPM().get_parameter_dict().keys())
    if PARAMETERS_TO_ESTIMATE.lower() == 'all':
        ppm_params_to_estimate = [item for item in ppm_full]
    elif PARAMETERS_TO_ESTIMATE.lower() == 'all_local':
        ppm_params_to_estimate = [item for item in ppm_full if 'Parent' not in item]
    else:
        raise Exception('Invalid parameter type. Must be one of: all, all_local')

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

    if MODEL_CONFIGURATION == 'Swin-XT':
        if MODEL_HEAD_CONFIGURATION == 'default':
            model = SwinTransformerV2(
                img_size=256,
                in_chans=2*NUM_CAM_VIEWS if DEPTH else NUM_CAM_VIEWS,
                num_classes=len_model_prediction,
                window_size=8,
                depths = [2, 3, 2],
                num_heads = [4, 8, 16],
                weights = torch.tensor(np.ones(7)) if PARAMETERS_TO_ESTIMATE == 'all' else torch.tensor(np.ones(4))
            )
        elif MODEL_HEAD_CONFIGURATION == 'increased':
            model = SwinTransformerV2(
                img_size=256,
                in_chans=2*NUM_CAM_VIEWS if DEPTH else NUM_CAM_VIEWS,
                num_classes=len_model_prediction,
                window_size=8,
                depths = [2, 3, 2],
                num_heads = [32, 64, 128],
                weights = torch.tensor(np.ones(7)) if PARAMETERS_TO_ESTIMATE == 'all' else torch.tensor(np.ones(4))
            )
    elif MODEL_CONFIGURATION == 'Swin-T':
        if MODEL_HEAD_CONFIGURATION == 'default':
            model = SwinTransformerV2(
                img_size=256,
                in_chans=2*NUM_CAM_VIEWS if DEPTH else NUM_CAM_VIEWS,
                num_classes=len_model_prediction,
                window_size=8,
                depths = [2, 2, 6, 2],
                num_heads = [4, 8, 16, 32],
                weights = torch.tensor(np.ones(7)) if PARAMETERS_TO_ESTIMATE == 'all' else torch.tensor(np.ones(4))
            )
        elif MODEL_HEAD_CONFIGURATION == 'increased':
            model = SwinTransformerV2(
                img_size=256,
                in_chans=2*NUM_CAM_VIEWS if DEPTH else NUM_CAM_VIEWS,
                num_classes=len_model_prediction,
                window_size=8,
                depths = [2, 2, 6, 2],
                num_heads = [16, 32, 64, 128],
                weights = torch.tensor(np.ones(7)) if PARAMETERS_TO_ESTIMATE == 'all' else torch.tensor(np.ones(4))
            )

    loss_fn = CombinedLoss(
        parameters_to_estimate=ppm_params_to_estimate,
        parameters_to_estimate_type=PARAMETERS_TO_ESTIMATE,
        location_parameters=ppm_params_location,
        rotation_parameters=ppm_params_rotation,
        shape_keys_parameters=ppm_params_shape_keys,
        scale_parameters=ppm_params_scale,
        way_to_combine_loss=WAY_TO_COMBINE_LOSS)

    if MODEL_EPOCH == 'best':
        event_file_val = os.path.join(MODEL_PATH, 'Loss_val', os.listdir(os.path.join(MODEL_PATH, 'Loss_val'))[0])
        event_acc_val = EventAccumulator(event_file_val)
        event_acc_val.Reload()

        loss_data_val = event_acc_val.Scalars('Loss')
        loss_data_val = [loss.value for loss in loss_data_val]

        epoch = np.argmin(loss_data_val) * VAL_FREQ

    elif MODEL_EPOCH == 'last':
        epoch = len([file for file in os.listdir(MODEL_PATH) if file.endswith('.pth')]) - 1

    else:
        try:
            epoch = int(MODEL_EPOCH)
        except:          
            raise ValueError('Invalid epoch choice. Choose from: best, last, or integer epoch at MODEL_PATH.')
        
        if epoch < 0 or epoch > len([file for file in os.listdir(MODEL_PATH) if file.endswith('.pth')]) - 1:
            raise ValueError('Invalid epoch number.')

    checkpoint = torch.load(os.path.join(MODEL_PATH, 'model_' + str(epoch) + '.pth'), map_location=torch.device('cpu'))
    model.load_state_dict(checkpoint['model_state_dict'])
    epoch = checkpoint['epoch']

    model.eval()

    print(f'Starting eval on epoch {epoch} for model found at {os.path.join(MODEL_PATH, "model_" + str(epoch) + ".pth")}')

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
    loss_list_of_dicts = []

    print('Starting inference loop')
    for batch in tqdm.tqdm(test_loader):
        ground_truth = batch['parameters_target_full'][0]
        file_id = batch['id'][0]

        with torch.no_grad():
            prediction = model(batch['input'])[0]

            target = batch['parameters_target'][0]
            loss = loss_fn(target[np.newaxis,...], prediction[np.newaxis,...], model.weights)

        loss_list_of_dicts.append(
            {
                'id': file_id,
                'path': TEST_DATASET,
                'loss': loss[0].item()
            }
        )

        prediction_export = map_output_to_ppm_dict(
            prediction=prediction,
            ppm_params_rotation_index=ppm_params_rotation_index,
            ppm_params_shape_keys_index=ppm_params_shape_keys_index,
            ppm_params_scale_index=ppm_params_scale_index,
            ppm_params_location_index=ppm_params_location_index,
            ppm_params_labels_full=ppm_full,
        )

        conversion_factor = 0.1923
        # multiply with conversion factor for all lo9cation params
        for parameter in ppm_params_location:
            prediction_export[parameter] *= conversion_factor

        ppm_prediction = BezierPPM(from_dict=prediction_export)
        ppm_prediction_point_cloud = ppm_prediction.points

        prediction_export['id'] = file_id
        prediction_export['path'] = TEST_DATASET
        prediction_list_of_dicts.append(prediction_export)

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

        if ground_truth_point_cloud.shape[0] != prediction_point_cloud.shape[0]:
            d = minimal_distances(ground_truth_point_cloud, prediction_point_cloud)
        else:
            d = distances(ground_truth_point_cloud, prediction_point_cloud)

        if ground_truth_point_cloud.shape[0] == prediction_point_cloud.shape[0]:
            dmin1 = minimal_distances(ground_truth_point_cloud, prediction_point_cloud)
        else:
            dmin1 = d
        dmin2 = minimal_distances(prediction_point_cloud, ground_truth_point_cloud)

        signed_distances = calculate_signed_distance_map(ground_truth_point_cloud, prediction_point_cloud)

        distances_list_of_dict = {
            'id': file_id,
            'path': path,
            'rmse': np.sqrt(np.mean(d**2)),
            'completeness_1mm': calculate_completeness(signed_distances, threshold=1),
            'completeness_2mm': calculate_completeness(signed_distances, threshold=2),
            'pompeiu_hausdorff': np.max([np.max(dmin1), np.max(dmin2)]),
            'chamfer_mean': np.mean(dmin1) + np.mean(dmin2)
        }

        return distances_list_of_dict

    distances_list_of_dict = Parallel(n_jobs=-1)(delayed(test_loop)(ground_truth_point_clouds[i], ppm_prediction_clouds[i], file_ids[i], TEST_DATASET) for i in range(len(ground_truth_point_clouds)))

    ground_truth_df = pd.DataFrame(ground_truth_list_of_dicts)
    prediction_df = pd.DataFrame(prediction_list_of_dicts)

    if os.path.exists(VALIDATION_EXPORT_PATH):
        shutil.rmtree(VALIDATION_EXPORT_PATH)
    os.makedirs(VALIDATION_EXPORT_PATH)

    ground_truth_df.to_csv(os.path.join(VALIDATION_EXPORT_PATH, 'ground_truth.csv'))
    prediction_df.to_csv(os.path.join(VALIDATION_EXPORT_PATH, 'inference_results.csv'))

    distances_df = pd.DataFrame(distances_list_of_dict)
    distances_df.to_csv(os.path.join(VALIDATION_EXPORT_PATH, 'distances.csv'))

    loss_df = pd.DataFrame(loss_list_of_dicts)
    loss_df.to_csv(os.path.join(VALIDATION_EXPORT_PATH, 'loss.csv'))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, required=True)
    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--model_epoch', type=str, default='best', required=False, help='Model epoch choice. Choose from: best (i.e., validation epoch with lowest overall loss), last (i.e., last trained epoch), or integer (i.e., epoch number)')
    parser.add_argument('--model_configuration', type=str, default='Swin-XT', required=False, help='Model configuration (Swin-XT, Swin-T)')
    parser.add_argument('--model_head_configuration', type=str, default='default', required=False, help='Model head configuration (default, increased)')
    parser.add_argument('--validation_export_path', type=str, required=True)
    parser.add_argument('--depth', action=argparse.BooleanOptionalAction, help='Whether to use depth images')
    parser.add_argument('--parameters_to_estimate', type=str, default='all', help='Parameters to estimate')
    parser.add_argument('--num_cam_views', type=int, default=25, required=False, help='Number of camera views per PPM sample')
    parser.add_argument('--way_to_combine_loss', type=str, default='sum', required=False, help='Loss-weighting strategy. choose from: sum, sum_divided_by_max, sum_divided_by_max_geol_squared, sum_divided_by_goal, GradNorm')
    parser.add_argument('--val_freq', type=int, default=3, help='Validation frequency')

    main(parser.parse_args())
