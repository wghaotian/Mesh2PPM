import torch
import os
import numpy as np
import pandas as pd
from pandas import read_csv
import yaml
import argparse
from joblib import Parallel, delayed
import tqdm
import shutil
from scipy.spatial import cKDTree
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from bezierppm import BezierPPM

from src.swin_transformer_v2 import SwinTransformerV2
from src.dataset import Mesh2PPMDataset
from src.losses import LocationLoss, GeodesicLoss6D, ShapeKeysLoss, ScaleLoss
from src.math_helpers import get_quaternion_from_rotation_matrix, compute_rotation_matrix_from_ortho6d

def distances(P, Q) -> np.array:
    """ Computes the distances between the paired points of two point clouds P and Q with same cardinality.

    Parameters
    ----------
    P : np.ndarray
    Q : np.ndarray

    Returns
    -------
    np.ndarray
        Distances between P and Q.
    """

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

    tree = cKDTree(Q)
    min_distances = tree.query(P, workers=-1)[0]

    return min_distances


def calculate_completeness(minimal_distances, threshold=1):
    """ Calculates the completeness of a point cloud.

    Parameters
    ----------
    minimal_distances : np.ndarray
        Signed distances between two point clouds.
    threshold : int, optional
        Threshold for the completeness calculation. The default is 1.

    Returns
    -------
    completeness : float
        Completeness of the point cloud within threshold.
    """

    completeness = np.sum(minimal_distances < threshold) / minimal_distances.shape[0]

    return completeness


def main(args):

    with open(args.configuration, 'r') as file:
        CONFIGURATION = yaml.safe_load(file)

    model = SwinTransformerV2(
        img_size=CONFIGURATION['model']['img_size'],
        in_chans=2*CONFIGURATION['model']['number_of_camera_views'] if CONFIGURATION['model']['depth'] else CONFIGURATION['model']['number_of_camera_views'],
        num_classes=188,
        window_size=CONFIGURATION['model']['window_size'],
        depths=CONFIGURATION['model']['depths'],
        num_heads=CONFIGURATION['model']['num_heads'],
        weights=torch.ones(4),
    )

    event_file_val = os.path.join(CONFIGURATION['model']['checkpoints_dir'], 'Loss_val', os.listdir(os.path.join(CONFIGURATION['model']['checkpoints_dir'], 'Loss_val'))[0])
    event_acc_val = EventAccumulator(event_file_val)
    event_acc_val.Reload()

    loss_data_val = event_acc_val.Scalars('Loss')
    loss_data_val = [loss.value for loss in loss_data_val]

    epoch = np.argmin(loss_data_val) * CONFIGURATION['stats']['val_freq']

    checkpoint = torch.load(os.path.join(CONFIGURATION['model']['checkpoints_dir'], 'model_' + str(epoch) + '.pth'), map_location=torch.device('cpu'))
    model.load_state_dict(checkpoint['model_state_dict'])
    epoch = checkpoint['epoch']

    model.eval()

    print(f'Starting eval on epoch {epoch} for model found at {os.path.join(CONFIGURATION["model"]["checkpoints_dir"], "model_" + str(epoch) + ".pth")}')

    ground_truth_list_of_dicts = []
    prediction_list_of_dicts = []


    test_dataset = Mesh2PPMDataset(
        dataset_dir=CONFIGURATION['dataset']['root_test'],
        depth=CONFIGURATION['model']['depth'],
        num_cam_views=CONFIGURATION['model']['number_of_camera_views'])

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False)
        
    location_loss = LocationLoss()
    rotation_loss = GeodesicLoss6D()
    shape_loss = ShapeKeysLoss()
    scale_loss = ScaleLoss()

    file_ids = []
    ground_truth_point_clouds = []
    ppm_prediction_clouds = []
    loss_list_of_dicts = []

    print('Starting inference loop')
    for batch in tqdm.tqdm(test_loader):
        model_input, ppm_parameters, point_clouds, file_identifiers = batch
        
        location_target = ppm_parameters['location'].squeeze(-1)
        rotation_target = ppm_parameters['rotation'].squeeze(-1)
        shape_target = ppm_parameters['shape'].squeeze(-1)
        scale_target = ppm_parameters['scale'].squeeze(-1)
        file_identifiers = file_identifiers[0]
        point_cloud = point_clouds[0]

        with torch.no_grad():
            prediction = model(model_input)

            location_parameters=test_dataset.location_parameters
            rotation_parameters=test_dataset.rotation_parameters
            scale_parameters=test_dataset.scale_parameters
            shape_parameters=test_dataset.shape_parameters
            location_prediction=prediction[:,:location_target.shape[-1]]
            rotation_prediction=prediction[:, location_target.shape[-1]+scale_target.shape[-1]+shape_target.shape[-1]:]
            scale_prediction=prediction[:, location_target.shape[-1]:location_target.shape[-1]+scale_target.shape[-1]]
            shape_prediction=prediction[:, location_target.shape[-1]+scale_target.shape[-1]:location_target.shape[-1]+scale_target.shape[-1]+shape_target.shape[-1]]
            
            location_loss_i = location_loss(location_target, location_prediction)
            scale_loss_i = scale_loss(scale_target, scale_prediction)
            shape_loss_i = shape_loss(shape_target, shape_prediction)
            rotation_loss_i = rotation_loss(rotation_target, rotation_prediction)
            
            loss = location_loss_i + scale_loss_i + shape_loss_i + rotation_loss_i
            
        loss_list_of_dicts.append(
            {
                'id': file_identifiers,
                'path': CONFIGURATION['dataset']['root_test'],
                'loss': loss.item()
            }
        )

        ground_truth_export = {}
        prediction_export = {}
        rotation_prediction=get_quaternion_from_rotation_matrix(compute_rotation_matrix_from_ortho6d(rotation_prediction.view(-1,6)[np.newaxis,...]))[0].view(-1)
        
        for i, parameter in enumerate(location_parameters):
            ground_truth_export[parameter] = location_target[0,i].item() / 1000
            prediction_export[parameter] = location_prediction[0,i].item() / 1000
            
        for i, parameter in enumerate(rotation_parameters):
            ground_truth_export[parameter] = rotation_target[0,i].item()
            prediction_export[parameter] = rotation_prediction[i].item()
            
        for i, parameter in enumerate(scale_parameters):
            ground_truth_export[parameter] = scale_target[0,i].item()
            prediction_export[parameter] = scale_prediction[0,i].item()
            
        for i, parameter in enumerate(shape_parameters):
            ground_truth_export[parameter] = shape_target[0,i].item()
            prediction_export[parameter] = shape_prediction[0,i].item()
        
        ppm_prediction = BezierPPM(from_dict=prediction_export)
        ppm_prediction_point_cloud = ppm_prediction.points

        prediction_export['id'] = file_identifiers
        prediction_export['path'] = CONFIGURATION['dataset']['root_test']
        prediction_list_of_dicts.append(prediction_export)

        ppm_ground_truth = BezierPPM(from_dict=ground_truth_export)
        ground_truth_point_cloud = ppm_ground_truth.points

        ground_truth_export['id'] = file_identifiers
        ground_truth_export['path'] = CONFIGURATION['dataset']['root_test']
        ground_truth_list_of_dicts.append(ground_truth_export)

        file_ids.append(file_identifiers)
        ground_truth_point_clouds.append(ground_truth_point_cloud)
        ppm_prediction_clouds.append(ppm_prediction_point_cloud)


    print('Starting evaluation loop')

    region_indices_df = read_csv(os.path.join('resources', 'mesh_region_indices.csv'))
    region_names = region_indices_df['Region'].values
    region_indices = {}
    for region in region_names:
        indices = eval(region_indices_df.loc[region_indices_df['Region'] == region, 'Indices'].values[0])
        region_indices[region] = indices

    def test_loop(ground_truth_point_cloud, prediction_point_cloud, file_identifiers, path, region_indices):

        d = distances(ground_truth_point_cloud, prediction_point_cloud)
        dmin1 = minimal_distances(ground_truth_point_cloud, prediction_point_cloud)
        dmin2 = minimal_distances(prediction_point_cloud, ground_truth_point_cloud)

        distances_list_of_dict = {
            'id': file_identifiers,
            'path': path,
            'rmse': np.sqrt(np.mean(d**2)),
            'completeness_1mm': calculate_completeness(dmin1, threshold=1),
            'completeness_2mm': calculate_completeness(dmin1, threshold=2),
            'pompeiu_hausdorff': np.max([np.max(dmin1), np.max(dmin2)]),
            'chamfer_mean': np.mean(dmin1) + np.mean(dmin2)
        }

        for region, indices in region_indices.items():
            ground_truth_point_cloud_region = ground_truth_point_cloud[indices]
            prediction_point_cloud_region = prediction_point_cloud[indices]
            
            d_region = distances(ground_truth_point_cloud_region, prediction_point_cloud_region)
            dmin1_region = minimal_distances(ground_truth_point_cloud_region, prediction_point_cloud_region)
            dmin2_region = minimal_distances(prediction_point_cloud_region, ground_truth_point_cloud_region)

            distances_list_of_dict[f'rmse_{region}'] = np.sqrt(np.mean(d_region**2))
            distances_list_of_dict[f'completeness_1mm_{region}'] = calculate_completeness(dmin1_region, threshold=1)
            distances_list_of_dict[f'completeness_2mm_{region}'] = calculate_completeness(dmin1_region, threshold=2)
            distances_list_of_dict[f'pompeiu_hausdorff_{region}'] = np.max([np.max(dmin1_region), np.max(dmin2_region)])
            distances_list_of_dict[f'chamfer_mean_{region}'] = np.mean(dmin1_region) + np.mean(dmin2_region)

        return distances_list_of_dict

    distances_list_of_dict = Parallel(n_jobs=-1)(
        delayed(test_loop)(
            ground_truth_point_clouds[i], 
            ppm_prediction_clouds[i], 
            file_ids[i], 
            CONFIGURATION['dataset']['root_test'], 
            region_indices
        ) for i in range(len(ground_truth_point_clouds))
    )
    
    ground_truth_df = pd.DataFrame(ground_truth_list_of_dicts)
    prediction_df = pd.DataFrame(prediction_list_of_dicts)

    export_folder = CONFIGURATION['stats']['csv_export_path'] + f" Epoch {epoch}"

    if os.path.exists(export_folder):
        shutil.rmtree(export_folder)
    os.makedirs(export_folder)

    ground_truth_df.to_csv(os.path.join(export_folder, 'ground_truth.csv'))
    prediction_df.to_csv(os.path.join(export_folder, 'inference_results.csv'))

    distances_df = pd.DataFrame(distances_list_of_dict)
    distances_df.to_csv(os.path.join(export_folder, 'distances.csv'))

    loss_df = pd.DataFrame(loss_list_of_dicts)
    loss_df.to_csv(os.path.join(export_folder, 'loss.csv'))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--configuration', required=True, help='Path to configuration file.')
    
    args = parser.parse_args()

    main(args)
