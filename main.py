import sys
from tqdm import tqdm
import numpy as np

import torch
from torch.utils.data import DataLoader

from src.dataset import Mesh2PPMDataset
from src.losses import Loss, CoVWeightingLoss
from src.blender_helpers import Ear
from src.math_helpers import hausdorff_dist, angular_distance_of_normal_vectors_of_the_quaternions
from src.utils import save_model, load_config, initialize_model, initialize_optimizer, check_available_device, TensorboardLogger

def main(args):
    
    config = load_config(args[1])

    train_data = Mesh2PPMDataset(**config['datasets']['train'], estimate_global_params=config['training']['estimate_global_params'])
    val_data = Mesh2PPMDataset(**config['datasets']['val'], estimate_global_params=config['training']['estimate_global_params'])
    train_dataset = DataLoader(train_data, batch_size=config['training']['num_batch'], shuffle=True)
    val_dataset = DataLoader(val_data, batch_size=config['training']['num_batch'], shuffle=False) 

    device = check_available_device()

    model, start_epoch = initialize_model(config, load_weights=True)
    model.to(device)
    optimizer = initialize_optimizer(model, config, start_epoch)

    log_metrics = {}
    log_metrics['train'] = {}
    log_metrics['val'] = {}
    logger = TensorboardLogger(config['training']['log_dir'])

    if config['loss']['type'] == 'cov_weighting':
        loss = CoVWeightingLoss(device,
                            config['training']['estimate_global_params'],
                            'huber',
                            'quat_hyper',
                            '',
                            1)
        if start_epoch > 0:
            raise AssertionError('Loss function type needs to start with epoch 0')
    elif config['loss']['type'] == 'combined':
        loss = Loss(config['training']['estimate_global_params'],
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

        log_metrics['train']['loss'] = np.zeros(len(train_dataset))
        if config["loss"]["type"] == 'cov_weighting':
            log_metrics['train']['loss_without_alphas'] = np.zeros(len(train_dataset))
            log_metrics['train']['alphas'] = np.zeros((len(train_dataset), 4))

        if config['logs']['figures']['train_params']:
                num_rotation_params = len([i for i, s in enumerate(config['training']['ppm_params_labels']) if 'Rotation' in s])
                log_metrics['train']['mse'] = np.zeros((len(train_dataset), len(config['training']['ppm_params_labels'])-num_rotation_params))
                log_metrics['train']['rmse'] = np.zeros((len(train_dataset), len(config['training']['ppm_params_labels'])-num_rotation_params))
                log_metrics['train']['mae'] = np.zeros((len(train_dataset), len(config['training']['ppm_params_labels'])-num_rotation_params))
                log_metrics['train']['rotation_angels_diff'] = np.zeros((len(train_dataset), int(num_rotation_params/4)))
                rotation_angels_diff_labels = [s[:-2] for i, s in enumerate(config['training']['ppm_params_labels']) if 'Rotation' in s and i%4 == 0]
                ppm_params_labels_barplot = [s for i, s in enumerate(config['training']['ppm_params_labels']) if 'Rotation' not in s]

        for i, batch in enumerate(tqdm(train_dataset)):
            data = batch['img'].to(device)
            gr_truth = batch['ppm_params'].to(device)

            prediction = model(data)

            if epoch == 0:
                logger.add_graph(model, data)
                logger.flush()

            if config["loss"]["type"] == 'cov_weighting':
                train_loss, alphas, train_loss_without_alphas_i = loss(prediction, gr_truth, return_alphas=True)
                log_metrics['train']['loss_without_alphas'][i] = train_loss_without_alphas_i
                log_metrics['train']['alphas'][i,:] = alphas.cpu().numpy()
            else:
                train_loss = loss(prediction, gr_truth)

            log_metrics['train']['loss'][i] = train_loss.item()

            optimizer.zero_grad()
            train_loss.backward()
            optimizer.step()

            if config['logs']['figures']['train_params']:
                with torch.no_grad():

                    param_i = 0
                    for param_description in config['training']['ppm_params_labels']:
                        if 'Rotation' in param_description:
                            continue
                        # Calculate error measures
                        # MSE
                        log_metrics['train']['mse'][i, param_i] = np.mean((prediction.cpu().numpy()[:,param_i] - gr_truth.cpu().numpy()[:,param_i])**2)
                        # calculate RMSE
                        log_metrics['train']['rmse'][i, param_i] = np.sqrt(log_metrics['train']['mse'][i, param_i])
                        # MAE
                        log_metrics['train']['mae'][i, param_i] = np.mean(np.abs(prediction.cpu().numpy()[:,param_i] - gr_truth.cpu().numpy()[:,param_i]))

                        param_i += 1


                    rotation_idx = [i for i, s in enumerate(config['training']['ppm_params_labels']) if 'Rotation' in s]
                    log_metrics['train']['rotation_angels_diff'][i,:] = torch.mean( torch.squeeze( angular_distance_of_normal_vectors_of_the_quaternions(torch.reshape(prediction.cpu()[:, rotation_idx], (prediction.shape[0],4,-1,)), torch.reshape(gr_truth.cpu()[:, rotation_idx], (gr_truth.shape[0],4,-1,))) ), dim=0 )

                if i == 0 and config['logs']['figures']['train_ears']:
                    logger.add_ear_img(config, prediction, data, type='train')
 
        if config['loss']['type'] == 'cov_weighting':
            log_metrics['train']['loss_without_alphas'] = np.mean(log_metrics['train']['loss_without_alphas'])

            log_metrics['train']['alphas'] = np.stack(log_metrics['train']['alphas']).mean(axis=0)
            logger.writer.add_scalars('Alphas',
                                { 'alpha 1' : log_metrics['train']['alphas'][0],
                                'alpha 2' : log_metrics['train']['alphas'][1],
                                'alpha 3' : log_metrics['train']['alphas'][2],
                                'alpha 4' : log_metrics['train']['alphas'][3],},
                                epoch + 1)
    
        if config['logs']['figures']['train_params']:
            logger.add_barplots(log_metrics, ppm_params_labels_barplot, rotation_angels_diff_labels)

        log_metrics['train']['loss'] = np.mean(log_metrics['train']['loss'])
        logger.writer.add_scalars('Training Loss', { 'Loss' : log_metrics['train']['loss'], }, epoch + 1)
        print('Training Loss: {:.4f}'.format(log_metrics['train']['loss']))

        model.eval()
        if config['loss']['type'] == 'cov_weighting':
            loss.to_eval()

        # validate model
        if epoch % config['training']['val_freq'] == 0:
            with torch.no_grad():
                print('Validating model...')
                log_metrics['val']['loss'] = np.zeros(len(val_dataset))

                if config['logs']['scalars']['val_hausdorff']:
                    log_metrics['val']['hausdorff_dist'] = []
                if config['logs']['figures']['val_params']:
                    num_rotation_params = len([i for i, s in enumerate(config['training']['ppm_params_labels']) if 'Rotation' in s])
                    log_metrics['val']['mse'] = np.zeros((len(val_dataset), len(config['training']['ppm_params_labels'])-num_rotation_params))
                    log_metrics['val']['rmse'] = np.zeros((len(val_dataset), len(config['training']['ppm_params_labels'])-num_rotation_params))
                    log_metrics['val']['mae'] = np.zeros((len(val_dataset), len(config['training']['ppm_params_labels'])-num_rotation_params))
                    log_metrics['val']['rotation_angels_diff'] = np.zeros((len(val_dataset), int(num_rotation_params/4)))
                    rotation_angels_diff_labels = [s[:-2] for i, s in enumerate(config['training']['ppm_params_labels']) if 'Rotation' in s and i%4 == 0]
                    ppm_params_labels_barplot = [s for i, s in enumerate(config['training']['ppm_params_labels']) if 'Rotation' not in s]

                for i, batch in enumerate(tqdm(val_dataset)):
                    data = batch['img'].to(device)
                    gr_truth = batch['ppm_params'].to(device)

                    prediction = model(data)
                    val_loss = loss(prediction, gr_truth)
                        
                    log_metrics['val']['loss'][i] = val_loss.item()

                    if config['logs']['figures']['val_params']:

                        param_i = 0
                        for param_description in config['training']['ppm_params_labels']:
                            if 'Rotation' in param_description:
                                continue
                            # Calculate error measures
                            # MSE
                            log_metrics['val']['mse'][i, param_i] = np.mean((prediction.cpu().numpy()[:,param_i] - gr_truth.cpu().numpy()[:,param_i])**2)
                            # calculate RMSE
                            log_metrics['val']['rmse'][i, param_i] = np.sqrt(log_metrics['val']['mse'][i, param_i])
                            # MAE
                            log_metrics['val']['mae'][i, param_i] = np.mean(np.abs(prediction.cpu().numpy()[:,param_i] - gr_truth.cpu().numpy()[:,param_i]))
                            param_i += 1

                        rotation_idx = [i for i, s in enumerate(config['training']['ppm_params_labels']) if 'Rotation' in s]
                        log_metrics['val']['rotation_angels_diff'][i,:] = torch.mean( torch.squeeze( angular_distance_of_normal_vectors_of_the_quaternions(torch.reshape(prediction.cpu()[:, rotation_idx], (prediction.shape[0],4,-1,)), torch.reshape(gr_truth.cpu()[:, rotation_idx], (gr_truth.shape[0],4,-1,))) ), dim=0 )

                    if config['logs']['scalars']['val_hausdorff']:
                        for prediction_i in range(prediction.shape[0]):
                            prediceted_ear = Ear()
                            prediction_ppm_params = {config['training']['ppm_params_labels'][i]: prediction[0][i] for i in range(len(config['training']['ppm_params_labels']))} 
                            prediceted_ear.set_ppm_params(prediction_ppm_params)
                            prediction_pt_cloud = prediceted_ear.get_pc()

                            log_metrics['val']['hausdorff_dist'].append(hausdorff_dist(prediction_pt_cloud, batch['pt_cloud'][prediction_i].numpy(), 'gen'))
                            

                    if i == 0 and config['logs']['figures']['val_ears']:
                        logger.add_ear_img(config, prediction, data, 'val')                     
                

                if config['logs']['scalars']['val_hausdorff']:
                    logger.writer.add_scalars('Validation Hausdorff Distance', { 
                        'Hausdorff Distance Min' : np.min(log_metrics['val']['hausdorff_dist']),
                        'Hausdorff Distance Max' : np.max(log_metrics['val']['hausdorff_dist']),
                        'Hausdorff Distance Mean' : np.mean(log_metrics['val']['hausdorff_dist']),
                        'Hausdorff Distance Median' : np.median(log_metrics['val']['hausdorff_dist']),
                        }, epoch + 1)

                if config['logs']['figures']['val_params']:
                    logger.add_barplots(log_metrics, ppm_params_labels_barplot, rotation_angels_diff_labels, 'val')
                    logger.flush()

                log_metrics['val']['loss'] = np.mean(log_metrics['val']['loss'])
                if config['loss']['type'] == 'cov_weighting':
                    print('LOSS train {} valid {}'.format(log_metrics['train']['loss_without_alphas'], log_metrics['val']['loss']))
                    logger.writer.add_scalars('Training vs. Validation Loss',
                                        { 'Training' : log_metrics['train']['loss_without_alphas'], 'Validation' : log_metrics['val']['loss'] },
                                        epoch + 1)
                else:
                    print('LOSS train {} valid {}'.format(log_metrics['train']['loss'], log_metrics['val']['loss']))
                    logger.writer.add_scalars('Training vs. Validation Loss',
                                        { 'Training' : log_metrics['train']['loss'], 'Validation' : log_metrics['val']['loss'] },
                                        epoch + 1)


        logger.flush()
        epoch += 1
        save_model(config['training']['model_dir'], epoch, model, log_metrics, optimizer, config['training']['ppm_params_labels'], config['loss']['type'])

if __name__ == '__main__':
    main(sys.argv)