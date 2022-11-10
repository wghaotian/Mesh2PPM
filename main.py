import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from tqdm import tqdm
from datetime import datetime
import toml
import os

from src.dataset import SonicomData

def initialize_optimizer(config, model):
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

def initialize_model(config):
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
    # TODO: refactor into functions/different files?!
    # set device
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')


    with open('./models/model_10_11_2022/config.toml') as f:
        config = toml.load(f)

    training_params = config['training']

    tb_writer = SummaryWriter('{}'.format(training_params['general_results_dir']+'/logs'))
    model_weight_dir = training_params['general_results_dir'] + '/model_weights'

    model = initialize_model(config)
    if 'resume_training_epoch' in training_params:
        # TODO: check if list is ordered
        trained_models = os.listdir(model_weight_dir)
        if len(trained_models) < training_params['resume_training_epoch']:
            Warning(f'No model weights for epoch {training_params["resume_training_epoch"]} found')
            print(f'Resuming training from epoch {len(trained_models)}')
            model = torch.load(model_weight_dir + f'/model_epoch_{len(trained_models)}')
            epoch = len(trained_models)
        else:
            print(f'Resuming training from epoch {training_params["resume_training_epoch"]}')
            model = torch.load(model_weight_dir + f'/model_epoch_{training_params["resume_training_epoch"]}')
            epoch = training_params['resume_training_epoch']
    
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

        running_loss = 0.
        loss_fn = F.mse_loss
    
        for i, batch in enumerate(tqdm(train_dataset)):
            data = batch['data'].to(device)
            gr_truth = batch['label'].to(device)

            out_dict = model(data)
            loss = loss_fn(out_dict['out'], gr_truth)
            running_loss += loss.item()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    
        avg_train_loss = running_loss / (i + 1)
        tb_writer.add_scalars('Training Loss', { 'Loss' : avg_train_loss, }, epoch + 1)
        print('Training Loss: {:.4f}'.format(avg_train_loss))

        model.train(False)

        # validate model
        # TODO: add more metrics
        # TODO: add support for images to tensorboard
        if epoch % val_freq == 0:
            print('Validating model...')
            running_vloss = 0.0
            for i, batch in enumerate(tqdm(val_dataset)):
                data = batch['data'].to(device)
                gr_truth = batch['label'].to(device)

                out_dict = model(data)
                vloss = loss_fn(out_dict['out'], gr_truth)
                running_vloss += vloss.item()
          
            avg_val_vloss = running_vloss / (i + 1)
            print('LOSS train {} valid {}'.format(avg_train_loss, avg_val_vloss))

            tb_writer.add_scalars('Training vs. Validation Loss',
                                { 'Training' : avg_train_loss, 'Validation' : avg_val_vloss },
                                epoch + 1)
            tb_writer.flush()

        # save model
        if not os.path.exists(model_weight_dir):
            os.makedirs(model_weight_dir)
        torch.save(model, '{}/model_epoch_{}'.format(model_weight_dir, epoch+1))

        epoch += 1


if __name__ == '__main__':
    main()