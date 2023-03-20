r"""Script to test the model on the test dataset."""
import sys
import os
from tqdm import tqdm
import numpy as np
import pandas as pd

import torch
from torch.utils.data import DataLoader

from src.dataset import Mesh2PPMDataset
from src.math_helpers import angular_distance_of_normal_vectors_of_the_quaternions
from src.utils import load_config, initialize_model, \
    initialize_optimizer, check_available_device, calc_hausdorff

def main(args):
    r"""Main function."""

    config = load_config(args[1])
    test_data = Mesh2PPMDataset(config, dataset_type='test', return_file_identifier=True)
    test_dataset = DataLoader(test_data, batch_size=1, shuffle=False)

    if 'force_cpu' in config['training'].keys():
        device = torch.device('cpu') if config['training']['force_cpu'] else check_available_device()
        if config['training']['force_cpu']:
            print(f'Using device {device}, as specified in config file.')
    else:
        device = check_available_device()

    model, start_epoch = initialize_model(device, config, load_weights=True)
    model.to(device)
    if torch.__version__ >= '2.0'and device == torch.device('cuda'):
        model = torch.compile(model, mode='reduce-overhead')
    optimizer = initialize_optimizer(model, config, start_epoch)

    model.train(False)

    params_labels = config['ppm_params_to_estimate']

    params_rotation_idx = [i for i, param in enumerate(config['ppm_params_to_estimate'])
        if 'rotation' in param.lower()]
    params_labels_rotation = [params_labels[i] for i in params_rotation_idx]
    params_labels_rotation = list(dict.fromkeys([sub[: -2] for sub in params_labels_rotation]))

    params_not_rotation_idx = [i for i, param in enumerate(config['ppm_params_to_estimate'])
        if 'rotation' not in param.lower()]
    params_labels_not_rotation = [params_labels[i] for i in params_not_rotation_idx]
    # params_labels_not_rotation = list(dict.fromkeys([sub[: -2] for sub in params_not_rotation_idx]))

    prediction_log = {
            'fileID': [],
    }

    target_log = {
            'fileID': [],
    }

    absolute_error_log = {
            'fileID': []
    }

    for param in params_labels:
        prediction_log[param] = []
        target_log[param] = []
        absolute_error_log[param] = []

    hausdorff_log = {
            'fileID': [],
    }

    hausdorff_stat = {
            'fileID': [],
            'Min': [],
            'Max': [],
            'Mean': [],
            'Std': [],
            'Mdn': [],
    }

    quat_error_log = {
            'fileID': [],
    }

    with torch.no_grad():
        for i, batch in enumerate(tqdm(test_dataset)):
            prediction_log['fileID'].append(batch['fileID'][0])
            target_log['fileID'].append(batch['fileID'][0])
            hausdorff_log['fileID'].append(batch['fileID'][0])
            absolute_error_log['fileID'].append(batch['fileID'][0])


            if config['model']['params']['use_depth']:
                data = torch.cat([batch['img'], batch['depth']], dim=1)
            else:
                data = batch['img']
            gr_truth = batch['ppm_params']

            prediction = model(data)

            for j, param in enumerate(params_labels):
                prediction_log[param].append(prediction[0][j].item())
                target_log[param].append(gr_truth[0][j].item())
            
            for j, param in enumerate(params_labels_not_rotation):
                absolute_error_log[param].append(abs(prediction[0][j].item()-gr_truth[0][j].item()))

            pt_hausdorff = calc_hausdorff(config, batch, prediction, 'point')[0]

            if i == 0:
                for point_i, point in enumerate(pt_hausdorff):
                    hausdorff_log[f'point_{point_i}'] = [point]
            else:
                for point_i, point in enumerate(pt_hausdorff):
                    hausdorff_log[f'point_{point_i}'].append(point)

            hausdorff_stat["fileID"].append(batch['fileID'][0])
            hausdorff_stat["Min"].append(np.min(pt_hausdorff))
            hausdorff_stat["Max"].append(np.max(pt_hausdorff))
            hausdorff_stat["Mean"].append(np.mean(pt_hausdorff))
            hausdorff_stat["Std"].append(np.std(pt_hausdorff))
            hausdorff_stat["Mdn"].append(np.median(pt_hausdorff))

            quat_error = np.rad2deg(
                angular_distance_of_normal_vectors_of_the_quaternions(
                        torch.reshape(
                            prediction[:,params_rotation_idx],
                            (prediction.shape[0],4,-1,)),
                        torch.reshape(
                            gr_truth[:,params_rotation_idx],
                            (gr_truth.shape[0],4,-1,))
                    )[0].cpu().detach().numpy()*2*np.pi
                )

            quat_error_log["fileID"].append(batch['fileID'][0])

            if i == 0:
                for param_i, err in enumerate(quat_error):
                    quat_error_log[params_labels_rotation[param_i]] = [err]
            else:
                for param_i, err in enumerate(quat_error):
                    quat_error_log[params_labels_rotation[param_i]].append(err)

    pred_df = pd.DataFrame(prediction_log)
    target_df = pd.DataFrame(target_log)
    hausdorff_df = pd.DataFrame(hausdorff_log)
    hausdorff_stat_df = pd.DataFrame(hausdorff_stat)
    quat_error_df = pd.DataFrame(quat_error_log)
    absolute_error_df = pd.DataFrame(absolute_error_log)

    absolute_error_df_min_logical = absolute_error_df.eq(absolute_error_df.min(axis=0), axis=1)
    absolute_error_df_max_logical = absolute_error_df.eq(absolute_error_df.max(axis=0), axis=1)

    absolute_error_df['best'] = False
    absolute_error_df.loc[absolute_error_df_min_logical.sum(axis=1).idxmax(axis=0),'best'] = True

    absolute_error_df['worst'] = False
    absolute_error_df.loc[absolute_error_df_max_logical.sum(axis=1).idxmax(axis=0),'worst'] = True

    if not os.path.exists(args[2]):
        os.makedirs(args[2])

    pred_df.to_csv(args[2]+'/prediction.csv', index=False)
    target_df.to_csv(args[2]+'/target.csv', index=False)
    absolute_error_df.to_csv(args[2]+'/absolute_error.csv', index=False)
    hausdorff_df.to_csv(args[2]+'/hausdorff.csv', index=False)
    hausdorff_stat_df.to_csv(args[2]+'/hausdorff_stat.csv', index=False)
    quat_error_df.to_csv(args[2]+'/quat_error.csv', index=False)

if __name__ == '__main__':
    main(sys.argv)
