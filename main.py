import toml
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import os
import numpy as np

from src.dataset import SonicomData
from src.helper import initialize_model, initialize_optimizer, check_available_device, load_model_weights

def main():
    # load config
    with open('./models/model_10_11_2022/config.toml') as f:
        config = toml.load(f)

    # set device
    device = check_available_device()

    training_params = config['training']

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

    # now let's train the model
    training_params = config['training']

    train_dataset = DataLoader(SonicomData(**config['datasets']['train']), batch_size=training_params['num_batch'], shuffle=True, num_workers=training_params['num_workers'])
    val_dataset = DataLoader(SonicomData(**config['datasets']['val']), batch_size=training_params['num_batch'], shuffle=False, num_workers=training_params['num_workers'])
    
    val_freq = training_params['val_freq']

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
            loss = loss_fn(prediction, gr_truth)
            running_loss[i] = loss.item()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    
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
                    vloss = loss_fn(prediction, gr_truth)
                    running_vloss[i] = vloss.item()
            
                avg_val_vloss = np.mean(running_vloss)
                print('LOSS train {} valid {}'.format(avg_train_loss, avg_val_vloss))

                # Calculate error measures
                # MSE
                val_mse = np.mean((prediction.cpu().numpy() - gr_truth.cpu().numpy())**2)
                # calculate RMSE
                val_rmse = np.mean(np.sqrt(np.mean((prediction.cpu().numpy() - gr_truth.cpu().numpy())**2, axis=0)))
                # MAE
                val_mae = np.mean(np.abs(prediction.cpu().numpy() - gr_truth.cpu().numpy()))

                tb_writer.add_scalars('Training vs. Validation Loss',
                                    { 'Training' : avg_train_loss, 'Validation' : avg_val_vloss },
                                    epoch + 1)
                tb_writer.add_scalars('Validation MSE',
                                    { 'MSE' : val_mse },
                                    epoch + 1)
                tb_writer.add_scalars('Validation RMSE',
                                    { 'RMSE' : val_rmse },
                                    epoch + 1)
                tb_writer.add_scalars('Validation MAE',    
                                    { 'MAE' : val_mae },
                                    epoch + 1)
                tb_writer.flush()

        # save model
        if not os.path.exists(model_weight_dir):
            os.makedirs(model_weight_dir)
        torch.save(model.state_dict(), '{}/model_epoch_{}.pt'.format(model_weight_dir, epoch+1))

        epoch += 1

if __name__ == '__main__':
    main()