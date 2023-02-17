import sys
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt

import torch
from torch.utils.data import DataLoader

from src.dataset import Mesh2PPMDataset
from src.losses import Loss, CoVWeightingLoss, HS_Loss, QuatHyperLoss
from src.utils import save_model, load_config, initialize_model, initialize_optimizer, check_available_device, TensorboardLogger, calc_hausdorff
from src.math_helpers import angular_distance_of_normal_vectors_of_the_quaternions

def main(args):
    
    config = load_config(args[1])
    train_data = Mesh2PPMDataset(config, type='train')
    val_data = Mesh2PPMDataset(config, type='val')
    train_dataset = DataLoader(train_data, batch_size=config['training']['num_batch'], shuffle=True)
    val_dataset = DataLoader(val_data, batch_size=config['training']['num_batch'], shuffle=False)

    device = check_available_device()

    model, start_epoch = initialize_model(config, load_weights=True)
    model.to(device)
    optimizer = initialize_optimizer(model, config, start_epoch)

    logger = TensorboardLogger(config['training']['log_dir'])

    if config['loss']['type'] == 'cov_weighting':
        loss = CoVWeightingLoss(device,
                            config['ppm_params_to_estimate'],
                            'huber',
                            'quat_hyper',
                            '',
                            1)
        if start_epoch > 0:
            raise AssertionError('Loss function type needs to start with epoch 0')
    if config['loss']['type'] == 'cov_weighting_penalized':
        loss = CoVWeightingLoss(device,
                            config['ppm_params_to_estimate'],
                            'huber',
                            'quat_hyper_penalized',
                            '',
                            1)
        if start_epoch > 0:
            raise AssertionError('Loss function type needs to start with epoch 0')
    elif config['loss']['type'] == 'combined':
        loss = Loss(config['ppm_params_to_estimate'],
                    'huber',
                    'quat_hyper')
    elif config['loss']['type'] == 'quat_hyper':
        loss = QuatHyperLoss()
    elif config['loss']['type'] == 'hausdorff':
        loss = HS_Loss(config,device)
    elif config['loss']['type'] == 'mse':
        loss = torch.functional.F.mse_loss
    else:
        raise NotImplementedError(f'Loss function {config["loss"]["type"]} is not implemented') 

    epoch = start_epoch
    epoch_train_loss = []
    epoch_val_loss = []
    while epoch in range(start_epoch, config['training']['num_epochs']):
        print('EPOCH {}:'.format(epoch + 1))
        logger.set_step()

        # train the model
        model.train(True)
        if 'cov_weighting' in config["loss"]["type"]:
            loss.to_train()

        train_epoch_loss = 0
        train_predictions = []
        train_targets = []
        if 'cov_weighting' in config["loss"]["type"]:
            train_alphas = []

        for i, batch in enumerate(tqdm(train_dataset)):
            if config['model']['params']['use_depth'] == True:
                data = torch.cat([batch['img'], batch['depth']], dim=1).to(device)
            else:
                data = batch['img'].to(device)
            gr_truth = batch['ppm_params'].to(device)

            prediction = model(data)

            if i == 0:
                logger.add_ear_img(config, prediction, batch, type='train')
                logger.flush()

            train_predictions.append(prediction.cpu().detach().numpy())
            train_targets.append(gr_truth.cpu().detach().numpy())

            if epoch == 0:
                logger.add_graph(model, data)
                logger.flush()

            if 'cov_weighting' in config["loss"]["type"]:
                train_loss, alphas, train_loss_without_alphas = loss(prediction, gr_truth, return_alphas=True)

                train_epoch_loss += train_loss_without_alphas
                train_alphas.append(alphas.cpu().detach().numpy())

            elif config["loss"]["type"] == 'hausdorff':
                train_loss = loss(prediction, batch['pt_cloud'].to(device))
                train_epoch_loss += train_loss.item()
            else:
                train_loss = loss(prediction, gr_truth)
                train_epoch_loss += train_loss.item()

            optimizer.zero_grad()
            train_loss.backward()
            optimizer.step()
        
        train_epoch_loss /= len(train_dataset)
        print('Train loss: {}'.format(train_epoch_loss))

        epoch_train_loss.append(train_epoch_loss)
        logger.writer.add_scalar('Loss Training', train_epoch_loss, epoch+1)
        logger.flush()

        train_predictions = np.concatenate(train_predictions, axis=0)
        train_targets = np.concatenate(train_targets, axis=0)

        ppm_params_rotation_idx = [i for i, param in enumerate(config['ppm_params_to_estimate']) if 'rotation' in param.lower()]
        

        ppm_params_non_rotation_idx = np.setdiff1d(np.arange(train_predictions.shape[1]), ppm_params_rotation_idx)


        train_predictions_rotation = train_predictions[:,ppm_params_rotation_idx]
        train_targets_rotation = train_targets[:, ppm_params_rotation_idx]

        train_predictions_non_rotation = train_predictions[:,ppm_params_non_rotation_idx]
        train_targets_non_rotation = train_targets[:, ppm_params_non_rotation_idx]

        train_mae = np.mean(np.abs(train_predictions_non_rotation - train_targets_non_rotation), axis=0)

        mae_barplot=plt.figure(figsize=(20,10))
        plt.bar(np.arange(len(train_mae)), train_mae)
        plt.xlabel('PPM parameter')
        plt.ylabel('MAE')
        plt.grid(visible=True, which='major', axis='both', )
        plt.title('Mean absolute error (MAE), Epoch {}'.format(epoch + 1))
        plt.xticks(np.arange(len(train_mae)), np.array(config['ppm_params_to_estimate'])[ppm_params_non_rotation_idx].tolist(), rotation=90, fontsize=8)
        plt.tight_layout()

        logger.writer.add_figure(f'PPM_Parameters_Train/MAE', mae_barplot, epoch+1)
        logger.flush()

        angle_diff = np.squeeze(torch.mean(angular_distance_of_normal_vectors_of_the_quaternions(torch.reshape(torch.Tensor(train_predictions_rotation), (train_predictions_rotation.shape[0],4,-1,)), torch.reshape(torch.Tensor(train_targets_rotation), (train_targets_rotation.shape[0],4,-1,))), axis=0).numpy())

        angle_diff_barplot=plt.figure(figsize=(20,10))
        plt.bar(np.arange(len(angle_diff)), np.rad2deg(angle_diff))
        plt.xlabel('PPM parameter')
        plt.ylabel('Rotation error (deg)')
        plt.grid(visible=True, which='major', axis='both', )
        plt.title('Epoch {}'.format(epoch + 1))
        plt.xticks(np.arange(len(angle_diff)), [s[:-2] for i, s in enumerate(np.array(config['ppm_params_to_estimate'])[ppm_params_rotation_idx].tolist()) if 'Rotation' in s and i%4 == 0], rotation=90, fontsize=8)
        plt.tight_layout()

        logger.writer.add_figure(f'PPM_Parameters_Train/Angular_difference', angle_diff_barplot, epoch+1)
        logger.flush()


        if 'cov_weighting' in config["loss"]["type"]:
            train_alphas = np.mean(np.reshape( np.concatenate(train_alphas, axis=-1), (4, len(train_dataset))), axis=1)
            
            logger.writer.add_scalars('Alphas',
                    { 'alpha 1' : train_alphas[0],
                    'alpha 2' : train_alphas[1],
                    'alpha 3' : train_alphas[2],
                    'alpha 4' : train_alphas[3],},
                    epoch + 1)
            logger.flush()

        with torch.no_grad():
            
            if epoch % config['training']['val_freq'] == 0:
                model.eval()
                if 'cov_weighting' in config["loss"]["type"]:
                    loss.to_eval()
                
                val_epoch_loss = 0
                val_predictions = []
                val_targets = []
                hausdorff_dist = []

                for i, batch in enumerate(tqdm(val_dataset)):
                    if config['model']['params']['use_depth'] == True:
                        data = torch.cat([batch['img'], batch['depth']], dim=1).to(device)
                    else:
                        data = batch['img'].to(device)
                    gr_truth = batch['ppm_params'].to(device)
                    prediction = model(data)

                    val_predictions.append(prediction.cpu().numpy())
                    val_targets.append(gr_truth.cpu().numpy())

                    if i == 0:
                        logger.add_ear_img(config, prediction, batch, 'val')
                        logger.flush()
                    hausdorff_dist.append(calc_hausdorff(config, batch, prediction, hausdorff_type=config['log']['hausdorff_type']))


                    if config["loss"]["type"] == 'cov_weighting':
                        val_loss = loss(prediction, gr_truth, return_alphas=False)
                    
                    elif config["loss"]["type"] == 'hausdorff':
                        val_loss = loss(prediction, batch['pt_cloud'].to(device))
                    else:
                        val_loss = loss(prediction, gr_truth)

                    val_epoch_loss += val_loss.item()
                
                val_epoch_loss /= len(val_dataset)
                print('Val loss: {}'.format(val_epoch_loss))

                epoch_val_loss.append(val_epoch_loss)
                logger.writer.add_scalars('Loss', 
                        {'Val': val_epoch_loss,
                        'Train': train_epoch_loss,},
                        epoch + 1)
                logger.flush()

                val_predictions = np.concatenate(val_predictions, axis=0)
                val_targets = np.concatenate(val_targets, axis=0)

                val_predictions_rotation = val_predictions[:,ppm_params_rotation_idx]
                val_targets_rotation = val_targets[:, ppm_params_rotation_idx]

                val_predictions_non_rotation = val_predictions[:,ppm_params_non_rotation_idx]
                val_targets_non_rotation = val_targets[:, ppm_params_non_rotation_idx]

                val_mae = np.mean(np.abs(val_predictions_non_rotation - val_targets_non_rotation), axis=0)

                mae_barplot=plt.figure(figsize=(20,10))
                plt.bar(np.arange(len(val_mae)), val_mae)
                plt.xlabel('PPM parameter')
                plt.ylabel('MAE')
                plt.grid(visible=True, which='major', axis='both', )
                plt.title('Mean absolute error (MAE), Epoch {}'.format(epoch + 1))
                plt.xticks(np.arange(len(val_mae)), np.array(config['ppm_params_to_estimate'])[ppm_params_non_rotation_idx].tolist(), rotation=90, fontsize=8)
                plt.tight_layout()

                logger.writer.add_figure(f'PPM_Parameters_Val/MAE', mae_barplot, epoch+1)
                logger.flush()

                angle_diff = np.squeeze(torch.mean(angular_distance_of_normal_vectors_of_the_quaternions(torch.reshape(torch.Tensor(val_predictions_rotation), (val_predictions_rotation.shape[0],4,-1,)), torch.reshape(torch.Tensor(val_targets_rotation), (val_targets_rotation.shape[0],4,-1,))), axis=0).numpy())

                angle_diff_barplot=plt.figure(figsize=(20,10))
                plt.bar(np.arange(len(angle_diff)), np.rad2deg(angle_diff))
                plt.xlabel('PPM parameter')
                plt.ylabel('Rotation error (deg)')
                plt.grid(visible=True, which='major', axis='both', )
                plt.title('Epoch {}'.format(epoch + 1))
                plt.xticks(np.arange(len(angle_diff)), [s[:-2] for i, s in enumerate(np.array(config['ppm_params_to_estimate'])[ppm_params_rotation_idx].tolist()) if 'Rotation' in s and i%4 == 0], rotation=90, fontsize=8)
                plt.tight_layout()

                logger.writer.add_figure(f'PPM_Parameters_Val/Angular_difference', angle_diff_barplot, epoch+1)
                logger.flush()

                if config['log']['hausdorff_type'] == 'point':
                    hausdorff_dist = np.vstack(hausdorff_dist)

                    logger.writer.add_scalars('Validation Hausdorff Distance', {
                        'Hausdorff Distance Min' : np.min(np.min(hausdorff_dist, axis=1)),
                        'Hausdorff Distance Max' : np.max(np.max(hausdorff_dist, axis=1)),
                        'Hausdorff Distance Mean' : np.mean(np.mean(hausdorff_dist, axis=1)),
                        'Hausdorff Distance Median' : np.median(np.median(hausdorff_dist, axis=1)),
                        }, epoch + 1)
                else:
                    hausdorff_dist = np.hstack(hausdorff_dist)
                    logger.writer.add_scalars('Validation Hausdorff Distance', { 
                        'Hausdorff Distance Min' : np.min(hausdorff_dist),
                        'Hausdorff Distance Max' : np.max(hausdorff_dist),
                        'Hausdorff Distance Mean' : np.mean(hausdorff_dist),
                        'Hausdorff Distance Median' : np.median(hausdorff_dist),
                        }, epoch + 1)

        logger.flush()
        epoch += 1
        save_model(config['training']['model_dir'], epoch, model, {'train_loss': epoch_train_loss, 'val_loss': epoch_val_loss}, optimizer, config['ppm_params_to_estimate'], config['loss']['type'])

if __name__ == '__main__':
    main(sys.argv)