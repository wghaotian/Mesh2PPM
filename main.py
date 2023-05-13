"""Main script for training the model."""

__author__ = "Florian Pausch, Felix Perfler"
__email__ = "florian.pausch@oeaw.ac.at, felix.perfler@oeaw.ac.at"
__version__ = "0.1.0"

import sys
import numpy as np
import torch
from tqdm import tqdm

from src.dataset import Mesh2PPMDataset
from src.utils import save_model, load_config, initialize_model, \
    initialize_optimizer, check_available_device, TensorboardLogger, \
    calc_hausdorff, initialize_loss, normalize_batch, initialize_scheduler
from src.math_helpers import get_quaternion_from_rotation_matrix

def main(args):
    r"""Main function for training the model."""

    config = load_config(args[1])
    train_data = Mesh2PPMDataset(config, dataset_type='train')
    val_data = Mesh2PPMDataset(config, dataset_type='val')
    train_dataset = torch.utils.data.DataLoader(train_data,
                        batch_size=config['training']['num_batch'],
                        shuffle=True)
    val_dataset = torch.utils.data.DataLoader(val_data,
                    batch_size=config['training']['num_batch'],
                    shuffle=False)

    if 'force_cpu' in config['training'].keys():
        device = torch.device('cpu') if config['training']['force_cpu'] else check_available_device()
        if config['training']['force_cpu']:
            print(f'Using device {device}, as specified in config file.')
    else:
        device = check_available_device()

    model, start_epoch = initialize_model(device, config, load_weights=True)
    model.to(device)
    # if torch.__version__ >= '2.0'and device == torch.device('cuda'):
    #     model = torch.compile(model, mode='reduce-overhead')
    optimizer = initialize_optimizer(model, config, start_epoch)

    if 'scheduler' in config.keys():
        scheduler = initialize_scheduler(optimizer, config, start_epoch)

    logger = TensorboardLogger(config['training']['log_dir'])

    loss = initialize_loss(config, device)

    epoch = start_epoch
    train_loss_over_epochs = []
    val_loss_over_epochs = []
    lowest_val_loss = {'value': np.Inf, 'epoch': 0}

    while epoch in range(start_epoch, config['training']['num_epochs']):
        logger.set_step()

        # train the model
        model.train(True)
        if 'cov_weighting' in config["loss"]["type"]:
            loss.to_train()

        train_epoch_loss = 0
        train_predictions = []
        train_targets = []

        if 'cov_weighting' in config["loss"]["type"]:
            train_epoch_alphas = []

        for i, batch in enumerate(tqdm(train_dataset)):
            if config['model']['params']['use_depth']:
                data = torch.cat([batch['img'], batch['depth']], dim=1).to(device)
            else:
                data = batch['img'].to(device)

            gr_truth = batch['ppm_params'].to(device)
            
            prediction = model(data)

            # perform z-score normalization
            gr_truth_normalized = normalize_batch(gr_truth, config['ppm_params_to_estimate'])
            prediction_normalized = normalize_batch(prediction, config['ppm_params_to_estimate'])

            train_predictions.append(prediction.cpu().detach().numpy())
            train_targets.append(gr_truth.cpu().detach().numpy())

            if i == 0:
                if 'GeodesicLoss6D' in config["loss"]["type"]:
                    logger.add_ear_img(config, get_quaternion_from_rotation_matrix(prediction).view(prediction.shape[0],-1), batch, dataset_type='Train')
                else:
                    logger.add_ear_img(config, prediction, batch, dataset_type='Train')

            if 'cov_weighting' in config["loss"]["type"]:
                train_loss, alphas, train_loss_without_alphas = loss(prediction_normalized,
                                                                    gr_truth_normalized,
                                                                    return_alphas=True)

                train_epoch_loss += train_loss_without_alphas
                train_epoch_alphas.append(alphas.cpu().detach().numpy())
            else:
                train_loss = loss(prediction_normalized, gr_truth_normalized)
                train_epoch_loss += train_loss.item()

            optimizer.zero_grad()
            train_loss.backward()
            optimizer.step()

        train_epoch_loss /= len(train_dataset)
        train_loss_over_epochs.append(train_epoch_loss)

        with torch.no_grad():

            if epoch % config['training']['val_freq'] == 0:
                model.eval()
                if 'cov_weighting' in config["loss"]["type"]:
                    loss.to_eval()

                val_epoch_loss = 0
                val_predictions = []
                val_targets = []
                val_epoch_hausdorff_distance = []

                for i, batch in enumerate(tqdm(val_dataset)):
                    if config['model']['params']['use_depth']:
                        data = torch.cat([batch['img'], batch['depth']], dim=1).to(device)
                    else:
                        data = batch['img'].to(device)
                    gr_truth = batch['ppm_params'].to(device)
                    prediction = model(data)

                    val_predictions.append(prediction.cpu().numpy())
                    val_targets.append(gr_truth.cpu().numpy())

                    if i == 0:
                        
                        if 'GeodesicLoss6D' in config["loss"]["type"]:
                            logger.add_ear_img(config, get_quaternion_from_rotation_matrix(prediction).view(prediction.shape[0],-1), batch, dataset_type='Validation')
                        else:
                            logger.add_ear_img(config, prediction, batch, dataset_type='Validation')


                    if 'GeodesicLoss6D' in config["loss"]["type"]:
                        val_epoch_hausdorff_distance.append(calc_hausdorff(config,
                            batch,
                            get_quaternion_from_rotation_matrix(prediction).view(prediction.shape[0],-1),
                            hausdorff_type=config['log']['hausdorff_type']))

                    else:
                        val_epoch_hausdorff_distance.append(calc_hausdorff(config,
                            batch,
                            prediction,
                            hausdorff_type=config['log']['hausdorff_type']))

                    val_loss = loss(prediction, gr_truth)
                    val_epoch_loss += val_loss.item()

                val_epoch_loss /= len(val_dataset)
                val_loss_over_epochs.append(val_epoch_loss)


        print(f'EPOCH {epoch}:')
        print(f'\tTrain loss: {train_epoch_loss}' + (f'\n\tVal loss: {val_epoch_loss}'\
            if epoch % config['training']['val_freq'] == 0 else ''))

        if val_epoch_loss < lowest_val_loss['value']:
            lowest_val_loss['value'] = val_epoch_loss
            lowest_val_loss['epoch'] = epoch

        if 'cov_weighting' in config["loss"]["type"]:
            train_epoch_alphas = np.mean(
                                    np.reshape(
                                        np.concatenate(train_epoch_alphas, axis=-1),
                                        (4, len(train_dataset)
                                    )
                                ),
                            axis=1)

        metrics_to_log = {
            'train_loss' : train_epoch_loss,
            # 'train_predictions': train_predictions,
            # 'train_targets': train_targets,
            'val_loss' : val_epoch_loss,
            # 'val_predictions': val_predictions,
            # 'val_targets': val_targets,
            'val_epoch_hausdorff_distance' : val_epoch_hausdorff_distance,
            'train_epoch_alphas' : train_epoch_alphas\
                if 'cov_weighting' in config["loss"]["type"] else None,
        }
        logger.log(config, epoch, metrics_to_log)
        if 'scheduler' in config.keys():
            scheduler.step()

        save_model(config['training']['model_dir'],
            epoch,
            model,
            {'train_loss': train_loss_over_epochs, 'val_loss': val_loss_over_epochs},
            optimizer,
            config['ppm_params_to_estimate'],
            config['loss']['type'])
        epoch += 1

    print(f'Lowest val loss was {lowest_val_loss["value"]} at epoch {lowest_val_loss["epoch"]}')

if __name__ == '__main__':
    main(sys.argv)
