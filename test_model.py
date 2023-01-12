import sys
import os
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

    params_labels = config['training']['ppm_params_labels']

    prediction_log = {
            'fileID': [],
    }

    target_log = {
            'fileID': [],
    }

    for param in params_labels:
        prediction_log[param] = []
        target_log[param] = []

    hausdorff_log = {
            'fileID': [],
    }


    with torch.no_grad():
        for i, batch in enumerate(tqdm(test_dataset)):
            prediction_log['fileID'].append(batch['fileID'][0])
            target_log['fileID'].append(batch['fileID'][0])
            hausdorff_log['fileID'].append(batch['fileID'][0])

            if config['model']['params']['use_depth'] == True:
                    data = torch.cat([batch['img'], batch['depth']], dim=1)
            else:
                data = batch['img']
            gr_truth = batch['ppm_params'][0]

            prediction = model(data)[0]

            for j, param in enumerate(params_labels):
                prediction_log[param].append(prediction[j].item())
                target_log[param].append(gr_truth[j].item())



    pred_df = pd.DataFrame(prediction_log)
    target_df = pd.DataFrame(target_log)

    if not os.path.exists(args[2]):
        os.makedirs(args[2])

    pred_df.to_csv(args[2]+'/prediction.csv', index=False)
    target_df.to_csv(args[2]+'/target.csv', index=False)

if __name__ == '__main__':
    main(sys.argv)