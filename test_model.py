import sys
from tqdm import tqdm
import numpy as np
import pandas as pd

import torch
from torch.utils.data import DataLoader

from src.dataset import Mesh2PPMDataset
from src.losses import Loss, CoVWeightingLoss
from src.math_helpers import angular_distance_of_normal_vectors_of_the_quaternions
from src.utils import load_config, initialize_model, calc_hausdorff

def main(args):

    config = load_config(args[1])
    test_data = Mesh2PPMDataset(**config['datasets']['test'], estimate_global_params=config['model']['params']['estimate_global_params'], depth=config['model']['params']['use_depth'], return_fileID=True)
    test_dataset = DataLoader(test_data, batch_size=1, shuffle=False)

    model, start_epoch = initialize_model(config, load_weights=True)

    if config['loss']['type'] == 'cov_weighting':
        loss = CoVWeightingLoss('cpu',
                            config['model']['params']['estimate_global_params'],
                            'huber',
                            'quat_hyper',
                            '',
                            1)
        if start_epoch > 0:
            raise AssertionError('Loss function type needs to start with epoch 0')
    elif config['loss']['type'] == 'combined':
        loss = Loss(config['model']['params']['estimate_global_params'],
                    'huber',
                    'quat_hyper')
    else:
        raise NotImplementedError(f'Loss function {config["loss"]["type"]} is not implemented') 

    loss.to_eval()
    model.train(False)

    rotation_idx = [i for i, s in enumerate(config['training']['ppm_params_labels']) if 'Rotation' in s]
    params_idx = [i for i, s in enumerate(config['training']['ppm_params_labels']) if 'Rotation' not in s]
    num_params = len(config['training']['ppm_params_labels'])
    num_rotation_params = len(rotation_idx)

    params_labels = config['training']['ppm_params_labels']
    rotation_params_labels = [params_labels[i] for i in rotation_idx]
    params_labels = [params_labels[i] for i in range(num_params) if i not in rotation_idx]
    num_params = len(params_labels)

    log_metrics = { 
                    'file_identifier': [],
                    'mse': [],
                    'rmse': [],
                    'mae': [],
                    'rotation_angels_diff': [],
                    'hausdorff': [],
                    'rotation_params_labels':[],
                    'params_labels':[],
                }

    with torch.no_grad():
        for i, batch in enumerate(tqdm(test_dataset)):
            log_metrics['params_labels'].append(params_labels)
            log_metrics['rotation_params_labels'].append(rotation_params_labels)

            log_metrics['file_identifier'].append(batch['fileID'][0])

            if config['model']['params']['use_depth'] == True:
                    data = torch.cat([batch['img'], batch['depth']], dim=1)
            else:
                data = batch['img']
            gr_truth = batch['ppm_params']

            prediction = model(data)

            mse = np.zeros(num_params)
            rmse = np.zeros(num_params)
            mae = np.zeros(num_params)

            for j, param_i in enumerate(params_idx):
                # Calculate error measures
                # MSE
                mse[j] = np.mean((prediction.numpy()[:,param_i] - gr_truth.numpy()[:,param_i])**2)
                # calculate RMSE
                rmse[j] = np.sqrt(np.mean((prediction.numpy()[:,param_i] - gr_truth.numpy()[:,param_i])**2))
                # MAE
                mae[j] = np.mean(np.abs(prediction.numpy()[:,param_i] - gr_truth.numpy()[:,param_i]))
            
            log_metrics['mse'].append(mse)
            log_metrics['rmse'].append(rmse)
            log_metrics['mae'].append(mae)

            rotation_idx = [i for i, s in enumerate(config['training']['ppm_params_labels']) if 'Rotation' in s]
            log_metrics['rotation_angels_diff'].append(torch.squeeze( angular_distance_of_normal_vectors_of_the_quaternions(torch.reshape(prediction[:, rotation_idx], (prediction.shape[0],4,-1,)), torch.reshape(gr_truth[:, rotation_idx], (gr_truth.shape[0],4,-1,))) ).tolist())

            log_metrics['hausdorff'].append(calc_hausdorff(config, batch['pt_cloud'], prediction, 'point'))

    log_df = pd.DataFrame(log_metrics)
    log_df.to_csv(args[2], index=False)

if __name__ == '__main__':
    main(sys.argv)