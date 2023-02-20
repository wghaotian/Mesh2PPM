import sys
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt

import torch
from torch.utils.data import DataLoader

from src.dataset import Mesh2PPMDataset
from src.losses import Loss, CoVWeightingLoss, HS_Loss, QuatHyperLoss
from src.utils import save_model, load_config, initialize_model, initialize_optimizer, check_available_device, TensorboardLogger, calc_hausdorff, initialize_loss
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
    
    loss = initialize_loss(config, device)

    epoch = start_epoch
    train_loss_over_epochs = []
    val_loss_over_epochs = []
    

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
            if config['model']['params']['use_depth'] == True:
                data = torch.cat([batch['img'], batch['depth']], dim=1).to(device)
            else:
                data = batch['img'].to(device)
            
            gr_truth = batch['ppm_params'].to(device)
            prediction = model(data)

            train_predictions.append(prediction.cpu().detach().numpy())
            train_targets.append(gr_truth.cpu().detach().numpy())

            if i == 0:
                logger.add_ear_img(config, prediction, batch, type='Train')

            if 'cov_weighting' in config["loss"]["type"]:
                train_loss, alphas, train_loss_without_alphas = loss(prediction, gr_truth, return_alphas=True)
                
                train_epoch_loss += train_loss_without_alphas
                train_epoch_alphas.append(alphas.cpu().detach().numpy())
            else:
                train_loss = loss(prediction, gr_truth)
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
                    if config['model']['params']['use_depth'] == True:
                        data = torch.cat([batch['img'], batch['depth']], dim=1).to(device)
                    else:
                        data = batch['img'].to(device)
                    gr_truth = batch['ppm_params'].to(device)
                    prediction = model(data)

                    val_predictions.append(prediction.cpu().numpy())
                    val_targets.append(gr_truth.cpu().numpy())

                    if i == 0:
                        logger.add_ear_img(config, prediction, batch, 'Validation')
                    val_epoch_hausdorff_distance.append(calc_hausdorff(config, batch, prediction, hausdorff_type=config['log']['hausdorff_type']))

                    val_loss = loss(prediction, gr_truth)
                    val_epoch_loss += val_loss.item()
                
                val_epoch_loss /= len(val_dataset)
                val_loss_over_epochs.append(val_epoch_loss)
        
        print('EPOCH {}:'.format(epoch + 1))
        print('\tTrain loss: {}'.format(train_epoch_loss) + ('\n\tVal loss: {}'.format(val_epoch_loss) if epoch % config['training']['val_freq'] == 0 else ''))

        # write to tensorboard
        logger.update(head='Loss',Train=train_epoch_loss, Train_VS_VAL={ 'Train' : train_epoch_loss, 'Validation' : val_epoch_loss } if epoch % config['training']['val_freq'] == 0 else None)

        if 'cov_weighting' in config["loss"]["type"]:
            train_epoch_alphas = np.mean(np.reshape( np.concatenate(train_epoch_alphas, axis=-1), (4, len(train_dataset))), axis=1)

            logger.update(head='Alphas', 
                Train={'Alpha 1' : train_epoch_alphas[0],
                       'Alpha 2' : train_epoch_alphas[1],
                       'Alpha 3' : train_epoch_alphas[2],
                       'Alpha 4' : train_epoch_alphas[3],}
                )
        
        if epoch % config['training']['val_freq'] == 0:
            if config['log']['hausdorff_type'] == 'point':
                val_epoch_hausdorff_distance = np.vstack(val_epoch_hausdorff_distance)

                logger.update(head='Hausdorff Distance', Validation={
                    'Hausdorff Distance Min' : np.min(np.min(val_epoch_hausdorff_distance, axis=1)),
                    'Hausdorff Distance Max' : np.max(np.max(val_epoch_hausdorff_distance, axis=1)),
                    'Hausdorff Distance Mean' : np.mean(np.mean(val_epoch_hausdorff_distance, axis=1)),
                    'Hausdorff Distance Median' : np.median(np.median(val_epoch_hausdorff_distance, axis=1)),
                    })
            else:
                val_epoch_hausdorff_distance = np.hstack(val_epoch_hausdorff_distance)
                logger.update(head='Hausdorff Distance', Validation={
                    'Hausdorff Distance Min' : np.min(val_epoch_hausdorff_distance),
                    'Hausdorff Distance Max' : np.max(val_epoch_hausdorff_distance),
                    'Hausdorff Distance Mean' : np.mean(val_epoch_hausdorff_distance),
                    'Hausdorff Distance Median' : np.median(val_epoch_hausdorff_distance),
                    })

        train_predictions = np.concatenate(train_predictions, axis=0)
        train_targets = np.concatenate(train_targets, axis=0)
        
        log_dict = {param: np.mean(np.abs(train_predictions[:,i] - train_targets[:,i])) 
                    for i, param in enumerate(config['ppm_params_to_estimate']) if 'shape_key' in param.lower()}
        if len(log_dict) > 0:
            logger.update(head='MAE Shape Keys', Train=log_dict)

        log_dict = {param: np.mean(np.abs(train_predictions[:,i] - train_targets[:,i])) 
                    for i, param in enumerate(config['ppm_params_to_estimate']) if 'location' in param.lower()}
        if len(log_dict) > 0:
            logger.update(head='MAE Location', Train=log_dict)
        
        log_dict = {param: np.mean(np.abs(train_predictions[:,i] - train_targets[:,i])) 
                    for i, param in enumerate(config['ppm_params_to_estimate']) if 'scale' in param.lower()}
        if len(log_dict) > 0:
            logger.update(head='MAE Scale', Train=log_dict)

        log_dict = {param[:-2]: torch.mean(angular_distance_of_normal_vectors_of_the_quaternions(
            torch.tensor(train_predictions[:,i:i+4]).unsqueeze(2).permute((2,1,0)), 
            torch.tensor(train_targets[:,i:i+4]).unsqueeze(2).permute((2,1,0)))).numpy()
            for i, param in enumerate(config['ppm_params_to_estimate']) if (('rotation' in param.lower()) and ('_W' in param))}
        if len(log_dict) > 0:
            logger.update(head='Angular Rotation Error', Train=log_dict)
            
        if epoch % config['training']['val_freq'] == 0:
            val_predictions = np.concatenate(val_predictions, axis=0)
            val_targets = np.concatenate(val_targets, axis=0)

            log_dict = {param: np.mean(np.abs(val_predictions[:,i] - val_targets[:,i])) for i, param in enumerate(config['ppm_params_to_estimate']) if 'shape_key' in param.lower()}
            if len(log_dict) > 0:
                logger.update(head='MAE Shape Keys', Validation=log_dict)

            log_dict = {param: np.mean(np.abs(val_predictions[:,i] - val_targets[:,i])) for i, param in enumerate(config['ppm_params_to_estimate']) if 'location' in param.lower()}
            if len(log_dict) > 0:
                logger.update(head='MAE Location', Validation=log_dict)

            log_dict = {param: np.mean(np.abs(val_predictions[:,i] - val_targets[:,i])) for i, param in enumerate(config['ppm_params_to_estimate']) if 'scale' in param.lower()}
            if len(log_dict) > 0:
                logger.update(head='MAE Scale', Validation=log_dict)
        
            log_dict = {param[:-2]: torch.mean(angular_distance_of_normal_vectors_of_the_quaternions(
                                    torch.tensor(val_predictions[:,i:i+4]).unsqueeze(2).permute((2,1,0)), 
                                    torch.tensor(val_targets[:,i:i+4]).unsqueeze(2).permute((2,1,0)))).numpy()
                        for i, param in enumerate(config['ppm_params_to_estimate']) if (('rotation' in param.lower()) and ('_W' in param))}            
            if len(log_dict) > 0:
                logger.update(head='Angular Rotation Error', Validation=log_dict)
        epoch += 1
        # save model
        save_model(config['training']['model_dir'], epoch, model, {'train_loss': train_loss_over_epochs, 'val_loss': val_loss_over_epochs}, optimizer, config['ppm_params_to_estimate'], config['loss']['type'])
        

if __name__ == '__main__':
    main(sys.argv)