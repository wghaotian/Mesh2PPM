import argparse
import concurrent.futures
import glob
import os

import numpy as np
import pandas as pd
from pandas import read_csv
from tqdm import tqdm
import torch

from src.model import ResNet

def main(args):
    parameter_names = read_csv('resources/PPM_params_default_v1.csv', index_col=0, header=None).index.values
    default_parameters = read_csv('./resources/PPM_params_default_v1.csv', index_col=0, header=None).values[:,0].astype(np.float32)
    estimated_parameter_names = read_csv(f'./resources/PPM_params_location.csv', index_col=0, header=None).index.values
    estimated_parameters_index = np.isin(parameter_names, estimated_parameter_names)

    model = ResNet({
        'model': {
            'params': {
            'num_in_chan': 50,
            'num_chan': 32,
            'kernel_size': 3,
            'post_block': False,
            'init_weights': False,
            },
        },
        'ppm_params_to_estimate': read_csv('./resources/PPM_params_location.csv', header=None).values.flatten().tolist(),
        'loss': {
            'type': 'mse',
        }
    })

    model.load_state_dict(torch.load(args.model_weights_path ,map_location=torch.device('cpu'))['model_state_dict'])

    model.eval()

    rows = []
    for file in tqdm(os.listdir(args.testset_dir + '/img')):
        x_1 = np.load(f'{args.testset_dir}/img/{file}')
        x_2 = np.load(f'{args.testset_dir}/depth/{file.replace("img_", "depth_")}')

        x = torch.cat([torch.tensor(x_1, dtype=torch.float32), torch.tensor(x_2, dtype=torch.float32)], dim=0)[np.newaxis, ...]

        model_out = model(x)
        estimated_parameters = default_parameters
        np.putmask(estimated_parameters,estimated_parameters_index,model_out.detach().numpy())
        out_dict = dict(zip(parameter_names, estimated_parameters))
        out_dict['path'] = args.testset_dir
        out_dict['id'] = file.split('/')[-1][4:-4]

        rows.append(out_dict)

    df = pd.DataFrame(rows)
    df.to_csv(args.csv_path, index=False)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-t', "--testset_dir", default='.', 
                        help='Path to the dir containing input data in .npy or .png to be evaluated')
    parser.add_argument('-o', "--csv_path", default=None, help='Dir to the csv that saves the results')
    parser.add_argument('-m', "--model_weights_path", default=None, help='Name of the model')
    
    args = parser.parse_args()

    main(args)