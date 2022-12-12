import toml
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import os
import numpy as np
import matplotlib.pyplot as plt
import json
import sys

from src.dataset import SonicomData
from src.LossFct import QuatGeoLoss, QuatEucLoss, QuatHyperLoss
from src.helper import initialize_model, initialize_optimizer, check_available_device, load_model_weights
from src.matlab_interface import MatlabInterface
from src.tensorboard_helpers import create_barplots

def main(args):
    # check if args[1] is a valid path
    if not os.path.isdir(args[1]):
        print("Invalid path to model directory")
        sys.exit(1)

    save_figs_to_tensorboard = False
    # read json config file
    with open('config.json') as f:
        global_config = json.load(f)

    # load model config
    with open(args[1] + '/config.toml') as f:
        config = toml.load(f)

    # set device
    device = check_available_device()

    training_params = config['training']
    training_params['general_results_dir'] = args[1]

    tb_writer = SummaryWriter('{}'.format(training_params['general_results_dir']+'/logs'))
    model_weight_dir = training_params['general_results_dir'] + '/model_weights'


    # now let's train the model
    training_params = config['training']
    label_list = config['model']['params']['label_list']

    semicom_train_data = SonicomData(**config['datasets']['train'], label_list=label_list)
    semicom_val_data = SonicomData(**config['datasets']['val'], label_list=label_list)

    train_dataset = DataLoader(semicom_train_data, batch_size=training_params['num_batch'], shuffle=True, num_workers=training_params['num_workers'])
    val_dataset = DataLoader(semicom_val_data, batch_size=training_params['num_batch'], shuffle=False, num_workers=training_params['num_workers'])
    
    val_freq = training_params['val_freq']

    mat = MatlabInterface(global_config['MatlabExecutablePath'])

    loss_fn_type = 'quat_hyper' # '', 'mse', 'huber', 'quat_geo', 'quat_euc', 'quat_hyper'
    loss_type = '' # '', 'img'

    model_config = config['model']
    model_config['params']['num_ppm_params'] = len(semicom_train_data.label_meanings)
    model_config['params']['num_in_chan'] = semicom_train_data.num_in_chan

    model = initialize_model(config)
    model, epoch = load_model_weights(model, training_params, model_weight_dir)
    model.to(device)

    optimizer = initialize_optimizer(config, model)
    if epoch > 0:
        checkpoint = torch.load(model_weight_dir + f'/model_epoch_{epoch}.pt')
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    avg_val_vloss = np.nan
    val_mae = np.nan
    val_mse = np.nan
    val_rmse = np.nan

    while epoch in range(training_params['num_epochs']):
        print('EPOCH {}:'.format(epoch + 1))

        # train the model
        model.train(True)

        running_loss = np.zeros(len(train_dataset))
        train_mse = np.zeros((len(train_dataset), len(semicom_train_data.label_meanings)))
        train_rmse = np.zeros((len(train_dataset), len(semicom_train_data.label_meanings)))
        train_mae = np.zeros((len(train_dataset), len(semicom_train_data.label_meanings)))
        
        match loss_fn_type: 
            case 'mse':
                loss_fn = nn.MSELoss()
            case 'huber':
                loss_fn = nn.HuberLoss()
            case 'quat_geo':
                loss_fn = QuatGeoLoss()
            case 'quat_euc':
                loss_fn = QuatEucLoss()
            case 'quat_hyper':
                loss_fn = QuatHyperLoss()
            case other:
                raise NotImplementedError('loss_fn_type %s is not implemented!' % loss_fn_type)

        for i, batch in enumerate(tqdm(train_dataset)):
            data = batch['data'].to(device)
            gr_truth = batch['label'].to(device)
            
            if epoch == 0:
                # add model description to tensorboard
                tb_writer.add_graph(model, data)
                tb_writer.flush()

            prediction = model(data)
            if loss_type == 'img':
                gr_truth_img = batch['img']
                
                if len(label_list) > 0:
                    prediction_full = batch['all_labels']
                    prediction_full[:,semicom_train_data.label_index] = prediction.cpu().detach()
                else:
                    prediction_full = prediction.cpu().detach()
                
                prediction_img = mat.create_img_from_ppm(prediction_full.numpy())

                loss = loss_fn(prediction_img.to(torch.float32).requires_grad_().to(device), gr_truth_img.to(torch.float32).requires_grad_().to(device))
            else:
                loss = loss_fn(prediction, gr_truth)

            running_loss[i] = loss.item()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                for param_i, param_description in enumerate(semicom_train_data.label_meanings):
                    # Calculate error measures
                    # MSE
                    train_mse[i, param_i] = np.mean((prediction.cpu().numpy()[:,param_i] - gr_truth.cpu().numpy()[:,param_i])**2)
                    # calculate RMSE
                    train_rmse[i, param_i] = np.sqrt(train_mse[i, param_i])
                    # MAE
                    train_mae[i, param_i] = np.mean(np.abs(prediction.cpu().numpy()[:,param_i] - gr_truth.cpu().numpy()[:,param_i]))

            if i == 0:
                if loss_type == 'img' and save_figs_to_tensorboard:
                    tb_writer.add_image('train/prediction', prediction_img[0], epoch + 1, dataformats='HW')
                    tb_writer.add_image('train/ground_truth', gr_truth_img[0], epoch + 1, dataformats='HW')
                elif save_figs_to_tensorboard:
                    if len(label_list) > 0:
                        prediction_full = batch['all_labels']
                        prediction_full[:,semicom_train_data.label_index] = prediction.cpu().detach()
                    else:
                        prediction_full = prediction.cpu().detach()
                    
                    prediction_img = mat.create_img_from_ppm(prediction_full[0,:].numpy())
                    gr_truth_img = batch['img']

                    tb_writer.add_image('train/prediction', prediction_img, epoch + 1, dataformats='HW')
                    tb_writer.add_image('train/ground_truth', gr_truth_img[0], epoch + 1, dataformats='HW')
    
        train_mse = np.mean(train_mse, axis=0)
        train_rmse = np.mean(train_rmse, axis=0)
        train_mae = np.mean(train_mae, axis=0)

        mse_barplot, rmse_barplot, mae_barplot = create_barplots(epoch, semicom_val_data, train_mse, train_rmse, train_mae)

        tb_writer.add_figure('PPM_Parameters_train/MSE', mse_barplot, epoch + 1)
        tb_writer.add_figure('PPM_Parameters_train/RMSE', rmse_barplot, epoch + 1)
        tb_writer.add_figure('PPM_Parameters_train/MAE', mae_barplot, epoch + 1)
        tb_writer.flush()

        avg_train_loss = np.mean(running_loss)
        tb_writer.add_scalars('Training Loss', { 'Loss' : avg_train_loss, }, epoch + 1)
        print('Training Loss: {:.4f}'.format(avg_train_loss))

        model.eval()

        # validate model
        if epoch % val_freq == 0:
            with torch.no_grad():
                print('Validating model...')
                running_vloss = np.zeros(len(val_dataset))
                val_mse = np.zeros((len(val_dataset), len(semicom_val_data.label_meanings)))
                val_rmse = np.zeros((len(val_dataset), len(semicom_val_data.label_meanings)))
                val_mae = np.zeros((len(val_dataset), len(semicom_val_data.label_meanings)))
                for i, batch in enumerate(tqdm(val_dataset)):
                    data = batch['data'].to(device)
                    gr_truth = batch['label'].to(device)

                    prediction = model(data)
                    if loss_type == 'img':
                        
                        if len(label_list) > 0:
                            prediction_full = batch['all_labels']
                            prediction_full[:,semicom_train_data.label_index] = prediction.cpu().detach()
                        else:
                            prediction_full = prediction.cpu().detach()
                        
                        prediction_img = mat.create_img_from_ppm(prediction_full.numpy())
                        gr_truth_img = batch['img']
                        vloss = loss_fn(prediction_img, gr_truth_img)
                    else:
                        vloss = loss_fn(prediction, gr_truth)
                        

                    running_vloss[i] = vloss.item()

                    if i == 0:
                        if loss_type == 'img' and save_figs_to_tensorboard:
                            tb_writer.add_image('val/prediction', prediction_img[0], epoch + 1, dataformats='HW')
                            tb_writer.add_image('val/ground_truth', gr_truth_img[0], epoch + 1, dataformats='HW')
                        elif save_figs_to_tensorboard:
                            gr_truth_img = batch['img']
                            
                            if len(label_list) > 0:
                                prediction_full = batch['all_labels']
                                prediction_full[:,semicom_train_data.label_index] = prediction.cpu().detach()
                            else:
                                prediction_full = prediction.cpu().detach()
                                    
                            prediction_img = mat.create_img_from_ppm(prediction_full[0,:].numpy())
                            tb_writer.add_image('val/prediction', prediction_img, epoch + 1, dataformats='HW')
                            tb_writer.add_image('val/ground_truth', gr_truth_img[0], epoch + 1, dataformats='HW')
                    for param_i, param_description in enumerate(semicom_val_data.label_meanings):
                        # Calculate error measures
                        # MSE
                        val_mse[i, param_i] = np.mean((prediction.cpu().numpy()[:,param_i] - gr_truth.cpu().numpy()[:,param_i])**2)
                        # calculate RMSE
                        val_rmse[i, param_i] = np.sqrt(val_mse[i, param_i])
                        # MAE
                        val_mae[i, param_i] = np.mean(np.abs(prediction.cpu().numpy()[:,param_i] - gr_truth.cpu().numpy()[:,param_i]))
                
                val_mse = np.mean(val_mse, axis=0)
                val_rmse = np.mean(val_rmse, axis=0)
                val_mae = np.mean(val_mae, axis=0)

                for param_i, param_description in enumerate(semicom_val_data.label_meanings):
                    tb_writer.add_scalars('Validation MSE'f'/{param_description}',
                                        { 'MSE' : np.mean(val_mse[param_i]) },
                                        epoch + 1)
                    tb_writer.add_scalars('Validation RMSE'f'/{param_description}',
                                        { 'RMSE' : np.mean(val_rmse[param_i]) },
                                        epoch + 1)
                    tb_writer.add_scalars('Validation MAE'f'/{param_description}',    
                                        { 'MAE' : np.mean(val_mae[param_i]) },
                                        epoch + 1)
                    tb_writer.flush()

                mse_barplot, rmse_barplot, mae_barplot = create_barplots(epoch, semicom_val_data, val_mse, val_rmse, val_mae)

                tb_writer.add_figure('PPM_Parameters_val/MSE', mse_barplot, epoch + 1)
                tb_writer.add_figure('PPM_Parameters_val/RMSE', rmse_barplot, epoch + 1)
                tb_writer.add_figure('PPM_Parameters_val/MAE', mae_barplot, epoch + 1)
                tb_writer.flush()

                avg_val_vloss = np.mean(running_vloss)
                print('LOSS train {} valid {}'.format(avg_train_loss, avg_val_vloss))

                tb_writer.add_scalars('Training vs. Validation Loss',
                                    { 'Training' : avg_train_loss, 'Validation' : avg_val_vloss },
                                    epoch + 1)
                tb_writer.flush()

        # save model
        if not os.path.exists(model_weight_dir):
            os.makedirs(model_weight_dir)
        torch.save({
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'epoch': epoch+1,
            'loss': avg_train_loss,
            'val_loss': avg_val_vloss,
            'train_mse': train_mse,
            'train_rmse': train_rmse,
            'train_mae': train_mae,
            'val_mse': val_mse,
            'val_rmse': val_rmse,
            'val_mae': val_mae,
            'label_list': label_list,
            }, '{}/model_epoch_{}.pt'.format(model_weight_dir, epoch+1))

        epoch += 1




if __name__ == '__main__':
    main(sys.argv)