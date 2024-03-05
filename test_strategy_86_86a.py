import torch
import os
import numpy as np
from pandas import read_csv
import pandas as pd
import argparse
from joblib import Parallel, delayed
import tqdm
import shutil
import scipy.spatial as spatial
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from bezierppm import BezierPPM

from src.swin_transformer_v2 import SwinTransformerV2
from src.ppm_helpers import map_output_to_ppm_dict
from src.dataset import Mesh2PPMDataset
from src.losses import GeodesicLoss6D, LocationLoss, ScaleLoss, CombinedLoss_local_without_rotation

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
    P : np.ndarray
    Q : np.ndarray

    Returns
    -------
    signed_distances : np.ndarray
        Signed distances between P and Q.
    """
    
    tree = spatial.cKDTree(Q)

    signed_distances = np.zeros(P.shape[0])
    for i, point in enumerate(P):
        dist, idx = tree.query(point)
        direction = (Q[idx] - point) / dist
        signed_distances[i] = np.dot(direction, Q[idx] - point)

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

    try:
        completeness = cumulative_distance_histogram[bin_edges[:-1] <= threshold][-1]
    except IndexError:
        completeness = 0

    return completeness

def count_pth_files(directory):
    total = 0
    for root, dirs, files in os.walk(directory):
        total += len([file for file in files if file.endswith('.pth')])
    return total

def main(args):

    TEST_DATASET = args.dataset
    MODEL_PATH_GLOBAL = args.model_path_global
    MODEL_PATH_LOCAL = args.model_path_local
    MODEL_EPOCHS = args.model_epochs
    MODEL_CONFIGURATION = args.model_configuration
    MODEL_WINDOW_SIZE = args.model_window_size
    VALIDATION_EXPORT_PATH = args.validation_export_path
    DEPTH = args.depth
    PARAMETERS_TO_ESTIMATE = args.parameters_to_estimate
    NUM_CAM_VIEWS = args.num_cam_views
    WAY_TO_COMBINE_LOSS = args.way_to_combine_loss
    VAL_FREQ = args.val_freq

    if os.path.exists(VALIDATION_EXPORT_PATH):
        shutil.rmtree(VALIDATION_EXPORT_PATH)
    os.makedirs(VALIDATION_EXPORT_PATH)

    ppm_full = list(BezierPPM().get_parameter_dict().keys())
    if PARAMETERS_TO_ESTIMATE.lower() == 'all':
        ppm_params_to_estimate = [item for item in ppm_full]
    elif PARAMETERS_TO_ESTIMATE.lower() == 'all_local':
        ppm_params_to_estimate = [item for item in ppm_full if 'Parent' not in item]
    else:
        raise Exception('Invalid parameter type. Must be one of: all, all_local')

    ppm_params_location = [item for item in ppm_params_to_estimate if 'Location' in item and 'Parent' not in item]
    ppm_params_rotation = [item for item in ppm_params_to_estimate if 'Rotation' in item and 'Parent' not in item]
    ppm_params_scale = [item for item in ppm_params_to_estimate if 'Scale' in item and 'Parent' not in item]
    ppm_params_shape_keys = [item for item in ppm_params_to_estimate if 'Shape_key' in item]
    
    if PARAMETERS_TO_ESTIMATE == 'all':
        ppm_params_location_global = [item for item in ppm_full if 'Location' in item and 'Parent' in item]
        ppm_params_rotation_global = [item for item in ppm_full if 'Rotation' in item and 'Parent' in item]
        ppm_params_scale_global = [item for item in ppm_full if 'Scale' in item and 'Parent' in item]

    models = ['model_remaining_parameters', 'model_rotation'] if PARAMETERS_TO_ESTIMATE == 'all_local' else \
        ['model_remaining_parameters', 'model_rotation', 'model_location_global', 'model_scale_global', 'model_rotation_global']

    if PARAMETERS_TO_ESTIMATE == 'all_local':
        model_remaining_parameters = SwinTransformerV2(
            img_size=256,
            in_chans=2*NUM_CAM_VIEWS if DEPTH else NUM_CAM_VIEWS,
            num_classes=len(ppm_params_location + ppm_params_scale + ppm_params_shape_keys + ppm_params_location_global + ppm_params_scale_global) \
                if PARAMETERS_TO_ESTIMATE == 'all' else len(ppm_params_location + ppm_params_scale + ppm_params_shape_keys),
            window_size=MODEL_WINDOW_SIZE,
            depths = [2, 3, 2] if MODEL_CONFIGURATION == 'Swin-XT' else [2, 2, 6, 2],
            num_heads = [32, 64, 128] if MODEL_CONFIGURATION == 'Swin-XT' else [16, 32, 64, 128],
            weights = torch.tensor(np.ones(3))
        )
        
        model_rotation = SwinTransformerV2(
            img_size=256,
            in_chans=2*NUM_CAM_VIEWS if DEPTH else NUM_CAM_VIEWS,
            num_classes=len(ppm_params_rotation + ppm_params_rotation_global)//4 * 6 \
                if PARAMETERS_TO_ESTIMATE == 'all' else len(ppm_params_rotation)//4 * 6,
            window_size=MODEL_WINDOW_SIZE,
            depths = [2, 3, 2] if MODEL_CONFIGURATION == 'Swin-XT' else [2, 2, 6, 2],
            num_heads = [32, 64, 128] if MODEL_CONFIGURATION == 'Swin-XT' else [16, 32, 64, 128],
            weights = torch.tensor(np.ones(1))
        )

    else:
        model_remaining_parameters = SwinTransformerV2(
            img_size=256,
            in_chans=2*NUM_CAM_VIEWS if DEPTH else NUM_CAM_VIEWS,
            num_classes=len(ppm_params_location + ppm_params_scale + ppm_params_shape_keys),
            window_size=MODEL_WINDOW_SIZE,
            depths = [2, 3, 2] if MODEL_CONFIGURATION == 'Swin-XT' else [2, 2, 6, 2],
            num_heads = [32, 64, 128] if MODEL_CONFIGURATION == 'Swin-XT' else [16, 32, 64, 128],
            weights = torch.tensor(np.ones(3))
        )
        
        model_rotation = SwinTransformerV2(
            img_size=256,
            in_chans=2*NUM_CAM_VIEWS if DEPTH else NUM_CAM_VIEWS,
            num_classes=len(ppm_params_rotation)//4 * 6,
            window_size=MODEL_WINDOW_SIZE,
            depths = [2, 3, 2] if MODEL_CONFIGURATION == 'Swin-XT' else [2, 2, 6, 2],
            num_heads = [32, 64, 128] if MODEL_CONFIGURATION == 'Swin-XT' else [16, 32, 64, 128],
            weights = torch.tensor(np.ones(1))
        )

        model_location_global = SwinTransformerV2(
            img_size=256,
            in_chans=2*NUM_CAM_VIEWS if DEPTH else NUM_CAM_VIEWS,
            num_classes=len(ppm_params_location_global),
            window_size=MODEL_WINDOW_SIZE,
            depths = [2, 3, 2] if MODEL_CONFIGURATION == 'Swin-XT' else [2, 2, 6, 2],
            num_heads = [32, 64, 128] if MODEL_CONFIGURATION == 'Swin-XT' else [16, 32, 64, 128], 
            weights = torch.tensor(np.ones(1))
        )

        model_scale_global = SwinTransformerV2(
            img_size=256,
            in_chans=2*NUM_CAM_VIEWS if DEPTH else NUM_CAM_VIEWS,
            num_classes=len(ppm_params_scale_global),
            window_size=MODEL_WINDOW_SIZE,
            depths = [2, 3, 2] if MODEL_CONFIGURATION == 'Swin-XT' else [2, 2, 6, 2],
            num_heads = [32, 64, 128] if MODEL_CONFIGURATION == 'Swin-XT' else [16, 32, 64, 128],
            weights = torch.tensor(np.ones(1))
        )

        model_rotation_global = SwinTransformerV2(
            img_size=256,
            in_chans=2*NUM_CAM_VIEWS if DEPTH else NUM_CAM_VIEWS,
            num_classes=len(ppm_params_rotation_global)//4 * 6,
            window_size=MODEL_WINDOW_SIZE,
            depths = [2, 3, 2] if MODEL_CONFIGURATION == 'Swin-XT' else [2, 2, 6, 2],
            num_heads = [32, 64, 128] if MODEL_CONFIGURATION == 'Swin-XT' else [16, 32, 64, 128],
            weights = torch.tensor(np.ones(1))
        )
     
    loss_fn_remaining_parameters = CombinedLoss_local_without_rotation(
        parameters_to_estimate=ppm_params_to_estimate,
        location_parameters=ppm_params_location,
        shape_keys_parameters=ppm_params_shape_keys,
        scale_parameters=ppm_params_scale,
        way_to_combine_loss=WAY_TO_COMBINE_LOSS,
        parameters_to_estimate_type=PARAMETERS_TO_ESTIMATE)  

    loss_fn_location = LocationLoss()
    loss_fn_rotation = GeodesicLoss6D()
    loss_fn_scale = ScaleLoss()  

    if MODEL_EPOCHS == 'best':
        event_file_local_params_val = [file for file in os.listdir(os.path.join(MODEL_PATH_LOCAL, 'logs', 'Loss_val')) if '.tfevents' in file]
        if len(event_file_local_params_val) > 1:
            print('WARNING: More than one event file found. Using the first one.')
        event_file_local_params_val = str(event_file_local_params_val[0])

        event_acc_local_params_val = EventAccumulator(os.path.join(MODEL_PATH_LOCAL, 'logs', 'Loss_val', event_file_local_params_val))
        event_acc_local_params_val.Reload()

        loss_data_local_params_val = event_acc_local_params_val.Scalars('Loss')
        loss_data_local_params_val = [loss.value for loss in loss_data_local_params_val]

        epoch_local_params = np.argmin(loss_data_local_params_val) * VAL_FREQ

        if PARAMETERS_TO_ESTIMATE == 'all':
            event_file_global_params_val = [file for file in os.listdir(os.path.join(MODEL_PATH_GLOBAL, 'logs', 'Loss_val')) if '.tfevents' in file]
            if len(event_file_global_params_val) > 1:
                print('WARNING: More than one event file found. Using the first one.')
            event_file_global_params_val = str(event_file_global_params_val[0])
            
            event_acc_global_params_val = EventAccumulator(os.path.join(MODEL_PATH_GLOBAL, 'logs', 'Loss_val', event_file_global_params_val))
            event_acc_global_params_val.Reload()

            loss_data_global_params_val = event_acc_global_params_val.Scalars('Loss')
            loss_data_global_params_val = [loss.value for loss in loss_data_global_params_val]

            epoch_global_params = np.argmin(loss_data_global_params_val) * VAL_FREQ

    elif MODEL_EPOCHS == 'last':
        if PARAMETERS_TO_ESTIMATE == 'all':
            epoch_global_params = len([file for file in os.listdir(os.path.join(MODEL_PATH_GLOBAL, 'models', models[2])) if file.endswith('.pth')]) - 1
        epoch_local_params = len([file for file in os.listdir(os.path.join(MODEL_PATH_LOCAL, 'models', models[0])) if file.endswith('.pth')]) - 1

    else:
        try:
            MODEL_EPOCHS = MODEL_EPOCHS.replace('[', '').replace(']', '').split(',')
            if PARAMETERS_TO_ESTIMATE == 'all':
                epoch_global_params = int(MODEL_EPOCHS[0])
                if epoch_global_params < 0 or epoch_global_params > count_pth_files(MODEL_PATH_GLOBAL) - 1:
                    raise ValueError('Invalid epoch number: epoch_global_params')
            
            epoch_local_params = int(MODEL_EPOCHS[1])
            if epoch_local_params < 0 or epoch_local_params > count_pth_files(MODEL_PATH_LOCAL) - 1:
                raise ValueError('Invalid epoch number: epoch_local_params')
            
        except:          
            raise ValueError('Invalid epoch choice. Choose from: best, last, or epochs (integer list) at MODEL_PATH_GLOBAL and MODEL_PATH_LOCAL.')

    for idx, model in enumerate(models):
        if 'global' not in model:
            checkpoint = torch.load(os.path.join(MODEL_PATH_LOCAL, 'models', model, 'model_' + str(epoch_local_params) + '.pth'), map_location=torch.device('cpu'))
        else:
            checkpoint = torch.load(os.path.join(MODEL_PATH_GLOBAL, 'models', model, 'model_' + str(epoch_global_params) + '.pth'), map_location=torch.device('cpu'))

        if model == 'model_remaining_parameters':
            model_remaining_parameters.load_state_dict(checkpoint['model_state_dict'])
            model_remaining_parameters.eval()
        elif model == 'model_rotation':
            model_rotation.load_state_dict(checkpoint['model_state_dict'])
            model_rotation.eval()
        elif model == 'model_location_global':
            model_location_global.load_state_dict(checkpoint['model_state_dict'])
            model_location_global.eval()
        elif model == 'model_scale_global':
            model_scale_global.load_state_dict(checkpoint['model_state_dict'])
            model_scale_global.eval()
        elif model == 'model_rotation_global':
            model_rotation_global.load_state_dict(checkpoint['model_state_dict'])
            model_rotation_global.eval()

    print(f'Starting eval on models found at\n \
          {os.path.join(MODEL_PATH_GLOBAL, "model_" + str(epoch_global_params) + ".pth")} and\n \
          {os.path.join(MODEL_PATH_LOCAL, "model_" + str(epoch_local_params) + ".pth")}') if PARAMETERS_TO_ESTIMATE == 'all' else \
    print(f'Starting eval on models found at\n \
          {os.path.join(MODEL_PATH_LOCAL, "model_" + str(epoch_local_params) + ".pth")}')

    ppm_params_location_idx = [ppm_full.index(item) for item in ppm_params_location if 'Parent' not in item]
    ppm_params_rotation_idx = [ppm_full.index(item) for item in ppm_params_rotation if 'Parent' not in item]
    ppm_params_scale_idx = [ppm_full.index(item) for item in ppm_params_scale if 'Parent' not in item]
    ppm_params_shape_keys_idx = [ppm_full.index(item) for item in ppm_params_shape_keys]

    if PARAMETERS_TO_ESTIMATE == 'all':
        ppm_params_location_global_idx = [ppm_full.index(item) for item in ppm_params_location_global if 'Parent' in item]
        ppm_params_rotation_global_idx = [ppm_full.index(item) for item in ppm_params_rotation_global if 'Parent' in item]
        ppm_params_scale_global_idx = [ppm_full.index(item) for item in ppm_params_scale_global if 'Parent' in item]

    target_list_of_dicts = []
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
    target_point_clouds = []
    ppm_prediction_clouds = []
    loss_list_of_dicts = []

    print('Starting inference loop')
    idx = -1
    for batch in tqdm.tqdm(test_loader):
        target = batch['parameters_target_full'][0]
        file_id = batch['id'][0]

        with torch.no_grad():
            prediction_model_rotation = model_rotation(batch['input'])
            prediction_model_remaining_parameters = model_remaining_parameters(batch['input'])

            if PARAMETERS_TO_ESTIMATE == 'all':
                prediction_model_location_global = model_location_global(batch['input'])
                prediction_model_scale_global = model_scale_global(batch['input'])
                prediction_model_rotation_global = model_rotation_global(batch['input'])

                prediction = torch.cat((prediction_model_location_global, \
                                        prediction_model_remaining_parameters[:, :len(ppm_params_location)], \
                                        prediction_model_remaining_parameters[:, len(ppm_params_location):len(ppm_params_location)+len(ppm_params_shape_keys)], \
                                        prediction_model_scale_global, \
                                        prediction_model_remaining_parameters[:, len(ppm_params_location)+len(ppm_params_shape_keys):], \
                                        prediction_model_rotation_global, \
                                        prediction_model_rotation
                            ), dim=1
                )

            else:
                prediction = torch.cat((prediction_model_remaining_parameters, prediction_model_rotation), dim=1).squeeze(0)

            if PARAMETERS_TO_ESTIMATE == 'all':
                target_location_global = target[ppm_params_location_global_idx]
                target_scale_global = target[ppm_params_scale_global_idx]
                target_rotation_global = target[ppm_params_rotation_global_idx]

            loss_rotation = loss_fn_rotation(target[ppm_params_rotation_idx][np.newaxis,...], prediction_model_rotation)
            loss_remaining_parameters, loss_location, loss_shape_keys, loss_scale = loss_fn_remaining_parameters(target[np.newaxis,...], \
                                                                     prediction_model_remaining_parameters, model_remaining_parameters.weights)

            loss = loss_rotation + loss_remaining_parameters

            if PARAMETERS_TO_ESTIMATE == 'all':
                loss_location_global = loss_fn_location(target_location_global[np.newaxis,...], prediction_model_location_global)
                loss_scale_global = loss_fn_scale(target_scale_global[np.newaxis,...], prediction_model_scale_global)
                loss_rotation_global = loss_fn_rotation(target_rotation_global[np.newaxis,...], prediction_model_rotation_global[np.newaxis,...])

                loss += loss_location_global + loss_scale_global + loss_rotation_global

        loss_list_of_dicts.append(
            {
                'id': file_id,
                'path': TEST_DATASET,
                'loss': loss.item(),
                'loss_rotation_global': loss_rotation_global.item() if PARAMETERS_TO_ESTIMATE == 'all' else None,
                'loss_rotation': loss_rotation.item(),
                'loss_remaining_parameters': loss_remaining_parameters.item(),
                'loss_location_global': loss_location_global.item() if PARAMETERS_TO_ESTIMATE == 'all' else None,
                'loss_location': loss_location.item(),
                'loss_shape_keys': loss_shape_keys.item(),
                'loss_scale_global': loss_scale_global.item() if PARAMETERS_TO_ESTIMATE == 'all' else None,
                'loss_scale': loss_scale.item(),
                'loss_rotation_global': loss_rotation_global.item() if PARAMETERS_TO_ESTIMATE == 'all' else None,
                'loss_rotation': loss_rotation.item()
            }
        )

        prediction_export = map_output_to_ppm_dict(
            prediction=prediction,
            ppm_params_rotation_index=ppm_params_rotation_global_idx + ppm_params_rotation_idx if PARAMETERS_TO_ESTIMATE == 'all' else ppm_params_rotation_idx,
            ppm_params_shape_keys_index=ppm_params_shape_keys_idx,
            ppm_params_scale_index=ppm_params_scale_global_idx + ppm_params_scale_idx if PARAMETERS_TO_ESTIMATE == 'all' else ppm_params_scale_idx,
            ppm_params_location_index=ppm_params_location_global_idx + ppm_params_location_idx if PARAMETERS_TO_ESTIMATE == 'all' else ppm_params_location_idx,
            ppm_params_labels_full=ppm_full,
        )

        ppm_prediction = BezierPPM(from_dict=prediction_export)
        ppm_prediction_point_cloud = ppm_prediction.points

        prediction_export['id'] = file_id
        prediction_export['path'] = TEST_DATASET
        prediction_list_of_dicts.append(prediction_export)

        target_export = dict(zip(ppm_full, [float(i) for i in list(target)]))
        for parameter in test_dataset.location_parameters:
            target_export[parameter] = target_export[parameter] / 1000
        ppm_target = BezierPPM(from_dict=target_export)
        target_point_cloud = ppm_target.points

        target_export['id'] = batch['id'][0]
        target_export['path'] = TEST_DATASET
        target_list_of_dicts.append(target_export)

        file_ids.append(file_id)
        target_point_clouds.append(target_point_cloud)
        ppm_prediction_clouds.append(ppm_prediction_point_cloud)

        if idx % 100 == 0:
            # camera settings
            radius = 0.2
            phi    = np.deg2rad(90)
            theta  = np.deg2rad(0)
            camera_offset = np.array([0.002491701, 0.066803074, 0.002296861])

            x, y, z = radius * np.cos(theta) * np.cos(phi), \
                radius * np.cos(theta) * np.sin(phi), \
                radius * np.sin(theta)#
            camera_location = np.array([x, y, z])

            if PARAMETERS_TO_ESTIMATE == 'all':
                camera_location += camera_offset
                camera_location_reference = camera_offset
            else:
                camera_location_reference = np.array([0.0, 0.0, 0.0])

            ppm_prediction.render(
                resolution=256,
                file_path=os.path.join(VALIDATION_EXPORT_PATH,'test_renderings'),
                file_name=file_id + '_prediction',
                depth=False,
                camera_location=camera_location,
                camera_location_reference=camera_location_reference
            )

            ppm_target.render(
                resolution=256,
                file_path=os.path.join(VALIDATION_EXPORT_PATH,'test_renderings'),
                file_name=file_id + '_target',
                depth=False,
                camera_location=camera_location,
                camera_location_reference=camera_location_reference
            )

        idx += 1


    print('Starting evaluation loop')
    def test_loop(target_point_cloud, prediction_point_cloud, file_id, path):

        if target_point_cloud.shape[0] != prediction_point_cloud.shape[0]:
            d = dmin1 = minimal_distances(target_point_cloud, prediction_point_cloud)
        else:
            d = dmin1 = distances(target_point_cloud, prediction_point_cloud)

        dmin2 = minimal_distances(prediction_point_cloud, target_point_cloud)
        signed_distances = calculate_signed_distance_map(target_point_cloud, prediction_point_cloud)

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

    distances_list_of_dict = Parallel(n_jobs=-1)(delayed(test_loop)(target_point_clouds[i], ppm_prediction_clouds[i], file_ids[i], TEST_DATASET) for i in range(len(target_point_clouds)))

    target_df = pd.DataFrame(target_list_of_dicts)
    prediction_df = pd.DataFrame(prediction_list_of_dicts)

    target_df.to_csv(os.path.join(VALIDATION_EXPORT_PATH, 'target.csv'))
    prediction_df.to_csv(os.path.join(VALIDATION_EXPORT_PATH, 'inference_results.csv'))

    distances_df = pd.DataFrame(distances_list_of_dict)
    distances_df.to_csv(os.path.join(VALIDATION_EXPORT_PATH, 'distances.csv'))

    loss_df = pd.DataFrame(loss_list_of_dicts)
    loss_df.to_csv(os.path.join(VALIDATION_EXPORT_PATH, 'loss.csv'))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, required=True)
    parser.add_argument('--model_path_global', type=str, required=False, help='Path to models trained on global parameters (i.e., global rotation, global scale, global location)')
    parser.add_argument('--model_path_local', type=str, required=True, help='Path to models trained on local parameters (i.e., local rotation, and local shape keys, local scale, local location)')
    parser.add_argument('--model_epochs', type=str, default='last', required=False, help='Model-epoch choice. Choose from: best (i.e., validation epoch with lowest overall loss for models trained on global parameters), last (i.e., last trained epoch), or integer list (i.e., epoch numbers for models trained on global and local parameters, respectively)')
    parser.add_argument('--model_configuration', type=str, default='Swin-XT', required=False, help='Model configuration (Swin-XT, Swin-T)')
    parser.add_argument('--model_window_size', type=int, default=8, required=False, help='Window size in Swin Transformer')
    parser.add_argument('--validation_export_path', type=str, required=True)
    parser.add_argument('--depth', action=argparse.BooleanOptionalAction, help='Whether to use depth images')
    parser.add_argument('--parameters_to_estimate', type=str, default='all_local', help='Parameters to estimate')
    parser.add_argument('--num_cam_views', type=int, default=25, required=False, help='Number of camera views per PPM sample')
    parser.add_argument('--way_to_combine_loss', type=str, default='sum', required=False, help='Loss-weighting strategy. choose from: sum, sum_divided_by_max, sum_divided_by_max_geol_squared, sum_divided_by_goal, GradNorm')
    parser.add_argument('--val_freq', type=int, default=3, help='Validation frequency')


    main(parser.parse_args())
