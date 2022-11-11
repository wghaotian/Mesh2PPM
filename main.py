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


def initialize_optimizer(config: dict, model: nn.Module) -> torch.optim:
    """Initialize optimizer

    Args:
    -----
        config (dict): config
        model (torch.nn.Module): model

    Returns:
    --------
        torch.optim.Optimizer: optimizer
    """

    optizer_type = config['optimizer']['type'].lower()
    if optizer_type == 'adam':
        optimizer = torch.optim.Adam(model.parameters(),**config['optimizer']['params'])
    elif optizer_type == 'sgd':
        optimizer = torch.optim.SGD(model.parameters(),**config['optimizer']['params'])
    else:
        raise NotImplementedError(f'optimizer {optizer_type} is not implemented')

    return optimizer

def initialize_model(config: dict) -> nn.Module:
    """Initialize model

    Args:
    -----
        config (dict): config

    Returns:
    --------
        torch.nn.Module: model
    """

    model_type = config['model']['description']['type'].lower()
    if model_type == 'sonicom_cnn3_zhou2021':
        from src.model import sonicom_cnn3_zhou2021
        model = sonicom_cnn3_zhou2021(config['model']['params'])
    else:
        raise NotImplementedError(f'model {model_type} is not implemented')

    print('-'*44)
    print("Model's state_dict:")
    print('-'*44)
    for param_tensor in model.state_dict():
        print(param_tensor, "\t", model.state_dict()[param_tensor].size())
    print('-'*44)
    print('-'*44)
    print(f'The model has {sum(p.numel() for p in model.parameters() if p.requires_grad):,} trainable parameters')
    print(f'The model has {sum(p.numel() for p in model.parameters() if not p.requires_grad):,} non trainable parameters')
    print(f'The model has {sum(p.numel() for p in model.parameters()):,} total parameters')
    print('-'*44)

    return model

def main():
    # set device
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    print(f'Using device {device}')

    with open('./models/model_10_11_2022/config.toml') as f:
        config = toml.load(f)

    training_params = config['training']

    tb_writer = SummaryWriter('{}'.format(training_params['general_results_dir']+'/logs'))
    model_weight_dir = training_params['general_results_dir'] + '/model_weights'

    model = initialize_model(config)
    if 'resume_training_epoch' in training_params:
        # TODO: check if(how) list is ordered
        if os.path.exists(model_weight_dir):
            trained_models = os.listdir(model_weight_dir)
            if len(trained_models) < training_params['resume_training_epoch']:
                Warning(f'No model weights for epoch {training_params["resume_training_epoch"]} found')
                print(f'Resuming training from epoch {len(trained_models)}')
                model = torch.load(model_weight_dir + f'/model_epoch_{len(trained_models)}.pt')
                epoch = len(trained_models)
            else:
                print(f'Resuming training from epoch {training_params["resume_training_epoch"]}')
                model = torch.load(model_weight_dir + f'/model_epoch_{training_params["resume_training_epoch"].pt}')
                epoch = training_params['resume_training_epoch']
        else:
            Warning(f'No model weights for epoch {training_params["resume_training_epoch"]} found')
            print(f'Starting new training')
            epoch = 0
    else:
        print(f'Starting new training')
        epoch = 0

    with tb_writer:
        tb_writer.add_graph(model, torch.zeros(32, 1, 32, 32))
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
        torch.save(model, '{}/model_epoch_{}.pt'.format(model_weight_dir, epoch+1))

        epoch += 1


if __name__ == '__main__':
    main()