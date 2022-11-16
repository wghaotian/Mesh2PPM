import toml
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import os
import numpy as np
import json

from src.dataset import SonicomData
from src.helper import initialize_model, initialize_optimizer, check_available_device, load_model_weights
from src.matlab_interface import MatlabInterface

def main():
    # read json config file
    with open('config.json') as f:
        global_config = json.load(f)

    # load model config
    with open(global_config['ModelConfig'] + '/config.toml') as f:
        config = toml.load(f)

    # set device
    device = check_available_device()

    training_params = config['training']
    training_params['general_results_dir'] = global_config['ModelConfig']

    tb_writer = SummaryWriter('{}'.format(training_params['general_results_dir']+'/logs'))
    model_weight_dir = training_params['general_results_dir'] + '/model_weights'

    model = initialize_model(config)
    model, epoch = load_model_weights(model, training_params, model_weight_dir)

    if epoch == 0:
        # add model description to tensorboard
        tb_writer.add_graph(model, torch.zeros(32, 1, 32, 32))
        tb_writer.flush()

    model.to(device)

    optimizer = initialize_optimizer(config, model)
    if epoch > 0:
        checkpoint = torch.load(model_weight_dir + f'/model_epoch_{epoch}.pt')
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    # now let's train the model
    training_params = config['training']

    train_dataset = DataLoader(SonicomData(**config['datasets']['train']), batch_size=training_params['num_batch'], shuffle=True, num_workers=training_params['num_workers'])
    val_dataset = DataLoader(SonicomData(**config['datasets']['val']), batch_size=training_params['num_batch'], shuffle=False, num_workers=training_params['num_workers'])
    
    val_freq = training_params['val_freq']

    mat = MatlabInterface(global_config['MatlabExecutablePath'])

    loss_type = 'hahah'

    while epoch in range(training_params['num_epochs']):
        print('EPOCH {}:'.format(epoch + 1))

        # train the model
        model.train(True)

        running_loss = np.zeros(len(train_dataset))
        loss_fn = F.mse_loss
    
        for i, batch in enumerate(tqdm(train_dataset)):
            data = batch['data'].to(device)
            gr_truth = batch['label'].to(device)

            prediction = model(data)
            if loss_type == 'img':
                prediction_img = mat.create_img_from_ppm(prediction.cpu().detach().numpy())
                gr_truth_img = batch['img']

                loss = loss_fn(prediction_img.to(torch.float32).requires_grad_().to(device), gr_truth_img.to(torch.float32).requires_grad_().to(device))
            else:
                loss = loss_fn(prediction, gr_truth)
            running_loss[i] = loss.item()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if i == 0:
                if loss_type == 'img':
                    tb_writer.add_image('train/prediction', prediction_img[0], epoch + 1, dataformats='HW')
                    tb_writer.add_image('train/ground_truth', gr_truth_img[0], epoch + 1, dataformats='HW')
                else:
                    prediction_img = mat.create_img_from_ppm(prediction[0].cpu().detach().numpy())
                    gr_truth_img = batch['img']

                    tb_writer.add_image('train/prediction', prediction_img, epoch + 1, dataformats='HW')
                    tb_writer.add_image('train/ground_truth', gr_truth_img[0], epoch + 1, dataformats='HW')
    
        avg_train_loss = np.mean(running_loss)
        tb_writer.add_scalars('Training Loss', { 'Loss' : avg_train_loss, }, epoch + 1)
        print('Training Loss: {:.4f}'.format(avg_train_loss))

        model.train(False)

        # validate model
        if epoch % val_freq == 0:
            with torch.no_grad():
                print('Validating model...')
                running_vloss = np.zeros(len(val_dataset))
                for i, batch in enumerate(tqdm(val_dataset)):
                    data = batch['data'].to(device)
                    gr_truth = batch['label'].to(device)

                    prediction = model(data)
                    if loss_type == 'img':
                        prediction_img = mat.create_img_from_ppm(prediction.cpu().detach().numpy())
                        gr_truth_img = batch['img']
                        vloss = loss_fn(prediction_img, gr_truth_img)
                    else:
                        vloss = loss_fn(prediction, gr_truth)
                        

                    running_vloss[i] = vloss.item()

                    if i == 0:
                        if loss_type == 'img':
                            tb_writer.add_image('val/prediction', prediction_img[0], epoch + 1, dataformats='HW')
                            tb_writer.add_image('val/ground_truth', gr_truth_img[0], epoch + 1, dataformats='HW')
                        else:
                            gr_truth_img = batch['img']
                            prediction_img = mat.create_img_from_ppm(prediction[0].cpu().detach().numpy())
                            tb_writer.add_image('val/prediction', prediction_img, epoch + 1, dataformats='HW')
                            tb_writer.add_image('val/ground_truth', gr_truth_img[0], epoch + 1, dataformats='HW')
            
                avg_val_vloss = np.mean(running_vloss)
                print('LOSS train {} valid {}'.format(avg_train_loss, avg_val_vloss))

                # Calculate error measures
                # MSE
                val_mse = np.mean((prediction.cpu().numpy() - gr_truth.cpu().numpy())**2, axis=0)
                # calculate RMSE
                val_rmse = np.mean(np.sqrt(np.mean((prediction.cpu().numpy() - gr_truth.cpu().numpy())**2, axis=0)), axis=0)
                # MAE
                val_mae = np.mean(np.abs(prediction.cpu().numpy() - gr_truth.cpu().numpy()), axis=0)

                # tb_writer.add_scalars('Training vs. Validation Loss',
                #                     { 'Training' : avg_train_loss, 'Validation' : avg_val_vloss },
                #                     epoch + 1)
                # tb_writer.add_scalars('Validation MSE',
                #                     { 'MSE' : val_mse },
                #                     epoch + 1)
                # tb_writer.add_scalars('Validation RMSE',
                #                     { 'RMSE' : val_rmse },
                #                     epoch + 1)
                # tb_writer.add_scalars('Validation MAE',    
                #                     { 'MAE' : val_mae },
                #                     epoch + 1)
                # tb_writer.flush()

        # save model
        if not os.path.exists(model_weight_dir):
            os.makedirs(model_weight_dir)
        torch.save({
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            }, '{}/model_epoch_{}.pt'.format(model_weight_dir, epoch+1))

        epoch += 1

if __name__ == '__main__':
    main()