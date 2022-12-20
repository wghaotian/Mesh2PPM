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
from src.math_helpers import hausdorff_dist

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

    avg_val_vloss = np.nan
    val_mae = np.nan
    val_mse = np.nan
    val_rmse = np.nan

    loss_fct_type = config['loss']['type']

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

    log_val_hausdorff = True

    while epoch in range(training_params['num_epochs']):
        print('EPOCH {}:'.format(epoch + 1))

        # train the model
        model.train(True)
        if loss_fct_type == 'cov_weighting':
            loss.to_train()

        running_loss = np.zeros(len(train_dataset))
        train_mse = np.zeros((len(train_dataset), len(ppm_params_labels)))
        train_rmse = np.zeros((len(train_dataset), len(ppm_params_labels)))
        train_mae = np.zeros((len(train_dataset), len(ppm_params_labels)))

        avg_alphas = []

        for i, batch in enumerate(tqdm(train_dataset)):
            data = batch['img'].to(device)
            gr_truth = batch['ppm_params'].to(device)
            
            if epoch == 0:
                # add model description to tensorboard
                tb_writer.add_graph(model, data)
                tb_writer.flush()

            prediction = model(data)
            if loss_fct_type == 'cov_weighting':
                train_loss, alphas = loss(prediction, gr_truth, return_alphas=True)
                avg_alphas.append(alphas.cpu().numpy())
            else:
                train_loss = loss(prediction, gr_truth)

            running_loss[i] = train_loss.item()

            optimizer.zero_grad()
            train_loss.backward()
            optimizer.step()

            with torch.no_grad():
                for param_i, param_description in enumerate(ppm_params_labels):
                    # Calculate error measures
                    # MSE
                    train_mse[i, param_i] = np.mean((prediction.cpu().numpy()[:,param_i] - gr_truth.cpu().numpy()[:,param_i])**2)
                    # calculate RMSE
                    train_rmse[i, param_i] = np.sqrt(train_mse[i, param_i])
                    # MAE
                    train_mae[i, param_i] = np.mean(np.abs(prediction.cpu().numpy()[:,param_i] - gr_truth.cpu().numpy()[:,param_i]))

                if i == 0:
                    prediceted_ear = Ear()
                    prediction_ppm_params = {ppm_params_labels[i]: prediction[0][i] for i in range(len(ppm_params_labels))} 
                    prediceted_ear.set_ppm_params(prediction_ppm_params)
                    path_to_img, _ = prediceted_ear.render(arg_res=256)
                    prediction_img = prediceted_ear.get_image(path_to_img)[0]
                    
                    tb_writer.add_image('train/prediction', prediction_img, epoch + 1, dataformats='HW')
                    tb_writer.add_image('train/ground_truth', data.cpu().numpy()[0][12], epoch + 1, dataformats='HW')
    
        if loss_fct_type == 'cov_weighting':
            avg_alphas = np.stack(avg_alphas).mean(axis=0)
            tb_writer.add_scalars('Alphas',
                                { 'alpha 1' : avg_alphas[0],
                                'alpha 2' : avg_alphas[1],
                                'alpha 3' : avg_alphas[2],
                                'alpha 4' : avg_alphas[3],},
                                epoch + 1)

        train_mse = np.mean(train_mse, axis=0)
        train_rmse = np.mean(train_rmse, axis=0)
        train_mae = np.mean(train_mae, axis=0)

        mse_barplot, rmse_barplot, mae_barplot = create_barplots(epoch, ppm_params_labels, train_mse, train_rmse, train_mae)

        tb_writer.add_figure('PPM_Parameters_train/MSE', mse_barplot, epoch + 1)
        tb_writer.add_figure('PPM_Parameters_train/RMSE', rmse_barplot, epoch + 1)
        tb_writer.add_figure('PPM_Parameters_train/MAE', mae_barplot, epoch + 1)
        tb_writer.flush()

        avg_train_loss = np.mean(running_loss)
        tb_writer.add_scalars('Training Loss', { 'Loss' : avg_train_loss, }, epoch + 1)
        print('Training Loss: {:.4f}'.format(avg_train_loss))

        model.eval()
        if loss_fct_type == 'cov_weighting':
            loss.to_eval()

        # validate model
        if epoch % val_freq == 0:
            with torch.no_grad():
                print('Validating model...')
                running_vloss = np.zeros(len(val_dataset))
                val_mse = np.zeros((len(val_dataset), len(ppm_params_labels)))
                val_rmse = np.zeros((len(val_dataset), len(ppm_params_labels)))
                val_mae = np.zeros((len(val_dataset), len(ppm_params_labels)))

                val_hausdorff_dist = np.zeros((len(val_dataset)))
                for i, batch in enumerate(tqdm(val_dataset)):
                    data = batch['img'].to(device)
                    gr_truth = batch['ppm_params'].to(device)

                    prediction = model(data)
                    val_loss = loss(prediction, gr_truth)
                        
                    running_vloss[i] = val_loss.item()

                    for param_i, param_description in enumerate(ppm_params_labels):
                        # Calculate error measures
                        # MSE
                        val_mse[i, param_i] = np.mean((prediction.cpu().numpy()[:,param_i] - gr_truth.cpu().numpy()[:,param_i])**2)
                        # calculate RMSE
                        val_rmse[i, param_i] = np.sqrt(val_mse[i, param_i])
                        # MAE
                        val_mae[i, param_i] = np.mean(np.abs(prediction.cpu().numpy()[:,param_i] - gr_truth.cpu().numpy()[:,param_i]))

                    if log_val_hausdorff:
                        hausdorff_dist_tmp = []
                        for ear_i in range(len(prediction)):
                            prediceted_ear = Ear()
                            prediction_ppm_params = {ppm_params_labels[i]: prediction[ear_i][i] for i in range(len(ppm_params_labels))} 
                            prediceted_ear.set_ppm_params(prediction_ppm_params)
                            prediction_pt_cloud = prediceted_ear.get_pc()


                            hausdorff_dist_tmp.append(hausdorff_dist(prediction_pt_cloud, batch['pt_cloud'][ear_i].cpu().numpy(), 'gen'))
                        val_hausdorff_dist[i] = np.mean(hausdorff_dist_tmp)

                    if i == 0:
                        prediceted_ear = Ear()
                        prediction_ppm_params = {ppm_params_labels[i]: prediction[0][i] for i in range(len(ppm_params_labels))} 
                        prediceted_ear.set_ppm_params(prediction_ppm_params)
                        path_to_img, _ = prediceted_ear.render(arg_res=256)
                        prediction_img = prediceted_ear.get_image(path_to_img)[0]
                        
                        tb_writer.add_image('val/prediction', prediction_img, epoch + 1, dataformats='HW')
                        tb_writer.add_image('val/ground_truth', data.cpu().numpy()[0][12], epoch + 1, dataformats='HW')                        
                
                val_mse = np.mean(val_mse, axis=0)
                val_rmse = np.mean(val_rmse, axis=0)
                val_mae = np.mean(val_mae, axis=0)

                val_hausdorff_dist = np.mean(val_hausdorff_dist)
                if log_val_hausdorff:
                    tb_writer.add_scalars('Validation Hausdorff Distance', { 'Hausdorff Distance' : val_hausdorff_dist, }, epoch + 1)

                for param_i, param_description in enumerate(ppm_params_labels):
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

                mse_barplot, rmse_barplot, mae_barplot = create_barplots(epoch, ppm_params_labels, val_mse, val_rmse, val_mae)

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
            'loss_fct_type': loss_fct_type,
            }, '{}/model_epoch_{}.pt'.format(model_weight_dir, epoch+1))

        epoch += 1

if __name__ == '__main__':
    main(sys.argv)