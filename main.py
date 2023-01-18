import sys
from tqdm import tqdm
import numpy as np

import torch
from torch.utils.data import DataLoader

from src.dataset import Mesh2PPMDataset
from src.losses import Loss, CoVWeightingLoss
from src.utils import save_model, load_config, initialize_model, initialize_optimizer, check_available_device, TensorboardLogger, calc_hausdorff

def main(args):
    
    config = load_config(args[1])
    train_data = Mesh2PPMDataset(**config['datasets']['train'], depth=config['model']['params']['use_depth'], ppm_params_to_estimate=config['model']['params']['estimate_params'])
    val_data = Mesh2PPMDataset(**config['datasets']['val'], depth=config['model']['params']['use_depth'], ppm_params_to_estimate=config['model']['params']['estimate_params'])
    train_dataset = DataLoader(train_data, batch_size=config['training']['num_batch'], shuffle=True)
    val_dataset = DataLoader(val_data, batch_size=config['training']['num_batch'], shuffle=False)

    device = check_available_device()

    model, start_epoch = initialize_model(config, load_weights=True)
    model.to(device)
    optimizer = initialize_optimizer(model, config, start_epoch)

    logger = TensorboardLogger(config['training']['log_dir'])

    if config['loss']['type'] == 'cov_weighting':
        loss = CoVWeightingLoss(device,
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

    epoch = start_epoch
    while epoch in range(start_epoch, config['training']['num_epochs']):
        print('EPOCH {}:'.format(epoch + 1))
        logger.set_step()

        # train the model
        model.train(True)
        if config["loss"]["type"] == 'cov_weighting':
            loss.to_train()

        for i, batch in enumerate(tqdm(train_dataset)):
            if config['model']['params']['use_depth'] == True:
                data = torch.cat([batch['img'], batch['depth']], dim=1).to(device)
            else:
                data = batch['img'].to(device)
            gr_truth = batch['ppm_params'].to(device)

            prediction = model(data)

            if epoch == 0:
                logger.add_graph(model, data)
                logger.flush()

            if config["loss"]["type"] == 'cov_weighting':
                train_loss, alphas, train_loss_without_alphas_i = loss(prediction, gr_truth, return_alphas=True)
            else:
                train_loss = loss(prediction, gr_truth)

            optimizer.zero_grad()
            train_loss.backward()
            optimizer.step()

        logger.flush()
        epoch += 1
        save_model(config['training']['model_dir'], epoch, model, {}, optimizer, config['training']['ppm_params_labels'], config['loss']['type'])

if __name__ == '__main__':
    main(sys.argv)