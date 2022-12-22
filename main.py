import toml
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import os
import numpy as np
import sys
from pandas import read_csv

from src.dataset import SonicomData, EarDataset
from src.losses import Loss, CoVWeightingLoss
from src.helper import initialize_model, initialize_optimizer, check_available_device, load_model_weights
from src.tensorboard_helpers import create_barplots
from src.blender_helpers import Ear
from src.math_helpers import hausdorff_dist, angular_distance_of_normal_vectors_of_the_quaternions

def main(args):
    # check if args[1] is a valid path
    if not os.path.isdir(args[1]):
        print("Invalid path to model directory")
        sys.exit(1)

    # load model config
    with open(args[1] + '/config.toml') as f:
        config = toml.load(f)

    # set device
    device = check_available_device()

    training_params = config['training']
    training_params['general_results_dir'] = args[1]

    tb_writer = SummaryWriter('{}'.format(training_params['general_results_dir']+'/logs'))
    model_weight_dir = training_params['general_results_dir'] + '/model_weights'


    estimate_global_params = False
    ppm_params_labels = read_csv('./resources/PPM_params_default_v1.csv', header=None).iloc[:,0].values
    if estimate_global_params:
        ppm_params_labels = list(ppm_params_labels)
    else:
        ppm_params_labels = list(ppm_params_labels)[10:]

    training_params = config['training']
    label_list = config['model']['params']['label_list']
    semicom_train_data = EarDataset(**config['datasets']['train'], estimate_global_params=estimate_global_params)
    semicom_val_data = EarDataset(**config['datasets']['val'], estimate_global_params=estimate_global_params, point_cloud=True)
    train_dataset = DataLoader(semicom_train_data, batch_size=training_params['num_batch'], shuffle=True)
    val_dataset = DataLoader(semicom_val_data, batch_size=training_params['num_batch'], shuffle=False)    
    
    val_freq = training_params['val_freq']

    model_config = config['model']
    if estimate_global_params:
        model_config['params']['num_ppm_params'] = 163
    else:
        model_config['params']['num_ppm_params'] = 153
    model_config['params']['num_in_chan'] = 25

    model = initialize_model(config)
    model, epoch = load_model_weights(model, training_params, model_weight_dir)
    model.to(device)

    optimizer = initialize_optimizer(config, model)
    if epoch > 0:
        checkpoint = torch.load(model_weight_dir + f'/model_epoch_{epoch}.pt')
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    loss_fct_type = config['loss']['type']
    log_figures = {
        'train_ears': True,
        'train_params': True,
        'val_ears': True,
        'val_params': True,
    }
    log_val_hausdorff = True

    log_metrics = {
        'train': {
        },
        'val': {
        }
    }

    if loss_fct_type == 'cov_weighting':
        loss = CoVWeightingLoss(device,
                            estimate_global_params,
                            'huber',
                            'quat_hyper',
                            '',
                            1)
        if epoch > 0:
            raise AssertionError('Loss function type needs to start with epoch 0')
    elif loss_fct_type == 'combined':
        loss = Loss(estimate_global_params,
                    'huber',
                    'quat_hyper')
    else:
        raise NotImplementedError(f'Loss function {loss_fct_type} is not implemented') 


    while epoch in range(training_params['num_epochs']):
        print('EPOCH {}:'.format(epoch + 1))

        # train the model
        model.train(True)
        if loss_fct_type == 'cov_weighting':
            loss.to_train()

        log_metrics['train']['loss'] = np.zeros(len(train_dataset))
        if loss_fct_type == 'cov_weighting':
            log_metrics['train']['loss_without_alphas'] = np.zeros(len(train_dataset))
            log_metrics['train']['alphas'] = np.zeros((len(train_dataset), 4))

        if log_figures['train_params']:
                num_rotation_params = len([i for i, s in enumerate(ppm_params_labels) if 'Rotation' in s])
                log_metrics['train']['mse'] = np.zeros((len(train_dataset), len(ppm_params_labels)-num_rotation_params))
                log_metrics['train']['rmse'] = np.zeros((len(train_dataset), len(ppm_params_labels)-num_rotation_params))
                log_metrics['train']['mae'] = np.zeros((len(train_dataset), len(ppm_params_labels)-num_rotation_params))
                log_metrics['train']['rotation_angels_diff'] = np.zeros((len(train_dataset), int(num_rotation_params/4)))
                rotation_angels_diff_labels = [s[:-2] for i, s in enumerate(ppm_params_labels) if 'Rotation' in s and i%4 == 0]
                ppm_params_labels_barplot = [s for i, s in enumerate(ppm_params_labels) if 'Rotation' not in s]

        for i, batch in enumerate(tqdm(train_dataset)):
            data = batch['img'].to(device)
            gr_truth = batch['ppm_params'].to(device)
            
            if epoch == 0:
                # add model description to tensorboard
                tb_writer.add_graph(model, data)
                tb_writer.flush()

            prediction = model(data)
            if loss_fct_type == 'cov_weighting':
                train_loss, alphas, train_loss_without_alphas_i = loss(prediction, gr_truth, return_alphas=True)
                log_metrics['train']['loss_without_alphas'][i] = train_loss_without_alphas_i
                log_metrics['train']['alphas'][i,:] = alphas.cpu().numpy()
            else:
                train_loss = loss(prediction, gr_truth)

            log_metrics['train']['loss'][i] = train_loss.item()

            optimizer.zero_grad()
            train_loss.backward()
            optimizer.step()

            if log_figures['train_params']:
                with torch.no_grad():

                    param_i = 0
                    for param_description in ppm_params_labels:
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


                    rotation_idx = [i for i, s in enumerate(ppm_params_labels) if 'Rotation' in s]
                    log_metrics['train']['rotation_angels_diff'][i,:] = torch.mean( torch.squeeze( angular_distance_of_normal_vectors_of_the_quaternions(torch.reshape(prediction.cpu()[:, rotation_idx], (prediction.shape[0],4,-1,)), torch.reshape(gr_truth.cpu()[:, rotation_idx], (gr_truth.shape[0],4,-1,))) ), dim=0 )

                if i == 0 and log_figures['train_ears']:
                    prediceted_ear = Ear()
                    prediction_ppm_params = {ppm_params_labels[i]: prediction[0][i] for i in range(len(ppm_params_labels))} 
                    prediceted_ear.set_ppm_params(prediction_ppm_params)
                    path_to_img, _ = prediceted_ear.render(arg_res=256)
                    prediction_img = prediceted_ear.get_image(path_to_img)[0]
                    
                    tb_writer.add_image('train/prediction', prediction_img, epoch + 1, dataformats='HW')
                    tb_writer.add_image('train/ground_truth', data.cpu().numpy()[0][12], epoch + 1, dataformats='HW')
    
        if loss_fct_type == 'cov_weighting':
            log_metrics['train']['loss_without_alphas'] = np.mean(log_metrics['train']['loss_without_alphas'])

            log_metrics['train']['alphas'] = np.stack(log_metrics['train']['alphas']).mean(axis=0)
            tb_writer.add_scalars('Alphas',
                                { 'alpha 1' : log_metrics['train']['alphas'][0],
                                'alpha 2' : log_metrics['train']['alphas'][1],
                                'alpha 3' : log_metrics['train']['alphas'][2],
                                'alpha 4' : log_metrics['train']['alphas'][3],},
                                epoch + 1)
    
        if log_figures['train_params']:
            log_metrics['train']['mse'] = np.mean(log_metrics['train']['mse'], axis=0)
            log_metrics['train']['rmse'] = np.mean(log_metrics['train']['rmse'], axis=0)
            log_metrics['train']['mae'] = np.mean(log_metrics['train']['mae'], axis=0)
            log_metrics['train']['rotation_angels_diff'] = np.mean(log_metrics['train']['rotation_angels_diff'], axis=0)
            mse_barplot, rmse_barplot, mae_barplot, angel_barplot = create_barplots(epoch, ppm_params_labels_barplot, rotation_angels_diff_labels, log_metrics['train']['mse'], log_metrics['train']['rmse'] , log_metrics['train']['mae'], log_metrics['train']['rotation_angels_diff'].tolist())

            tb_writer.add_figure('PPM_Parameters_train/MSE', mse_barplot, epoch + 1)
            tb_writer.add_figure('PPM_Parameters_train/RMSE', rmse_barplot, epoch + 1)
            tb_writer.add_figure('PPM_Parameters_train/MAE', mae_barplot, epoch + 1)
            tb_writer.add_figure('PPM_Parameters_train/Angel', angel_barplot, epoch + 1)
            tb_writer.flush()

        log_metrics['train']['loss'] = np.mean(log_metrics['train']['loss'])
        tb_writer.add_scalars('Training Loss', { 'Loss' : log_metrics['train']['loss'], }, epoch + 1)
        print('Training Loss: {:.4f}'.format(log_metrics['train']['loss']))

        model.eval()
        if loss_fct_type == 'cov_weighting':
            loss.to_eval()

        # validate model
        if epoch % val_freq == 0:
            with torch.no_grad():
                print('Validating model...')
                log_metrics['val']['loss'] = np.zeros(len(val_dataset))

                if log_val_hausdorff:
                    log_metrics['val']['hausdorff_dist'] = []
                if log_figures['val_params']:
                    num_rotation_params = len([i for i, s in enumerate(ppm_params_labels) if 'Rotation' in s])
                    log_metrics['val']['mse'] = np.zeros((len(val_dataset), len(ppm_params_labels)-num_rotation_params))
                    log_metrics['val']['rmse'] = np.zeros((len(val_dataset), len(ppm_params_labels)-num_rotation_params))
                    log_metrics['val']['mae'] = np.zeros((len(val_dataset), len(ppm_params_labels)-num_rotation_params))
                    log_metrics['val']['rotation_angels_diff'] = np.zeros((len(val_dataset), int(num_rotation_params/4)))
                    rotation_angels_diff_labels = [s[:-2] for i, s in enumerate(ppm_params_labels) if 'Rotation' in s and i%4 == 0]
                    ppm_params_labels_barplot = [s for i, s in enumerate(ppm_params_labels) if 'Rotation' not in s]

                for i, batch in enumerate(tqdm(val_dataset)):
                    data = batch['img'].to(device)
                    gr_truth = batch['ppm_params'].to(device)

                    prediction = model(data)
                    val_loss = loss(prediction, gr_truth)
                        
                    log_metrics['val']['loss'][i] = val_loss.item()

                    if log_figures['val_params']:

                        param_i = 0
                        for param_description in ppm_params_labels:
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

                        rotation_idx = [i for i, s in enumerate(ppm_params_labels) if 'Rotation' in s]
                        log_metrics['val']['rotation_angels_diff'][i,:] = torch.mean( torch.squeeze( angular_distance_of_normal_vectors_of_the_quaternions(torch.reshape(prediction.cpu()[:, rotation_idx], (prediction.shape[0],4,-1,)), torch.reshape(gr_truth.cpu()[:, rotation_idx], (gr_truth.shape[0],4,-1,))) ), dim=0 )

                    if log_val_hausdorff:
                        for prediction_i in range(prediction.shape[0]):
                            prediceted_ear = Ear()
                            prediction_ppm_params = {ppm_params_labels[i]: prediction[0][i] for i in range(len(ppm_params_labels))} 
                            prediceted_ear.set_ppm_params(prediction_ppm_params)
                            prediction_pt_cloud = prediceted_ear.get_pc()

                            log_metrics['val']['hausdorff_dist'].append(hausdorff_dist(prediction_pt_cloud, batch['pt_cloud'][prediction_i].numpy(), 'gen'))
                            

                    if i == 0 and log_figures['val_ears']:
                        prediceted_ear = Ear()
                        prediction_ppm_params = {ppm_params_labels[i]: prediction[0][i] for i in range(len(ppm_params_labels))} 
                        prediceted_ear.set_ppm_params(prediction_ppm_params)
                        path_to_img, _ = prediceted_ear.render(arg_res=256)
                        prediction_img = prediceted_ear.get_image(path_to_img)[0]
                        
                        tb_writer.add_image('val/prediction', prediction_img, epoch + 1, dataformats='HW')
                        tb_writer.add_image('val/ground_truth', data.cpu().numpy()[0][12], epoch + 1, dataformats='HW')                        
                

                if log_val_hausdorff:
                    tb_writer.add_scalars('Validation Hausdorff Distance', { 
                        'Hausdorff Distance Min' : np.min(log_metrics['val']['hausdorff_dist']),
                        'Hausdorff Distance Max' : np.max(log_metrics['val']['hausdorff_dist']),
                        'Hausdorff Distance Mean' : np.mean(log_metrics['val']['hausdorff_dist']),
                        'Hausdorff Distance Median' : np.median(log_metrics['val']['hausdorff_dist']),
                        }, epoch + 1)

                if log_figures['val_params']:
                    log_metrics['val']['mse'] = np.mean(log_metrics['val']['mse'], axis=0)
                    log_metrics['val']['rmse'] = np.mean(log_metrics['val']['rmse'], axis=0)
                    log_metrics['val']['mae'] = np.mean(log_metrics['val']['mae'], axis=0)
                    log_metrics['val']['rotation_angels_diff'] = np.mean(log_metrics['val']['rotation_angels_diff'], axis=0)
                    mse_barplot, rmse_barplot, mae_barplot, angel_barplot = create_barplots(epoch, ppm_params_labels_barplot, rotation_angels_diff_labels, log_metrics['val']['mse'], log_metrics['val']['rmse'] , log_metrics['val']['mae'], log_metrics['train']['rotation_angels_diff'].tolist())

                    tb_writer.add_figure('PPM_Parameters_val/MSE', mse_barplot, epoch + 1)
                    tb_writer.add_figure('PPM_Parameters_val/RMSE', rmse_barplot, epoch + 1)
                    tb_writer.add_figure('PPM_Parameters_val/MAE', mae_barplot, epoch + 1)
                    tb_writer.add_figure('PPM_Parameters_val/Angel', angel_barplot, epoch + 1)
                    tb_writer.flush()

                log_metrics['val']['loss'] = np.mean(log_metrics['val']['loss'])
                if loss_fct_type == 'cov_weighting':
                    print('LOSS train {} valid {}'.format(log_metrics['train']['loss_without_alphas'], log_metrics['val']['loss']))
                    tb_writer.add_scalars('Training vs. Validation Loss',
                                        { 'Training' : log_metrics['train']['loss_without_alphas'], 'Validation' : log_metrics['val']['loss'] },
                                        epoch + 1)
                else:
                    print('LOSS train {} valid {}'.format(log_metrics['train']['loss'], log_metrics['val']['loss']))
                    tb_writer.add_scalars('Training vs. Validation Loss',
                                        { 'Training' : log_metrics['train']['loss'], 'Validation' : log_metrics['val']['loss'] },
                                        epoch + 1)

                tb_writer.flush()

        # save model
        if not os.path.exists(model_weight_dir):
            os.makedirs(model_weight_dir)
        torch.save({
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'epoch': epoch+1,
            'log_metrics': log_metrics,
            'label_list': label_list,
            'loss_fct_type': loss_fct_type,
            }, '{}/model_epoch_{}.pt'.format(model_weight_dir, epoch+1))

        epoch += 1

if __name__ == '__main__':
    main(sys.argv)