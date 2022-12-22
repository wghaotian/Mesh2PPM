import torch
import torch.nn as nn
import os
import warnings
from sys import platform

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
    elif model_type == 'sonicom_cnn3_zhou2021_ext':
        from src.model import sonicom_cnn3_zhou2021_ext
        model = sonicom_cnn3_zhou2021_ext(config['model']['params'])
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

def load_model_weights(model: nn.Module, training_params: dict, model_weight_dir: str) -> tuple:
    """Load model weights

    Args:
    -----
        training_params (dict): training parameters
        model_weight_dir (str): model weight directory

    Returns:
    --------
        tuple(nn.model, int): model, epoch
    """
    if 'resume_training_epoch' in training_params:

        if os.path.exists(model_weight_dir):
            trained_models = os.listdir(model_weight_dir)
            if len(trained_models) < training_params['resume_training_epoch']:
                warnings.warn(f'No model weights for epoch {training_params["resume_training_epoch"]} found')
                model_file = model_weight_dir + f'/model_epoch_{len(trained_models)}.pt'
                epoch = len(trained_models)
            else:
                model_file = model_weight_dir + f'/model_epoch_{training_params["resume_training_epoch"]}.pt'
                epoch = training_params['resume_training_epoch']
                # delete all model weights after the epoch to resume training
                for i in range(training_params['resume_training_epoch']+1, len(trained_models)+1):
                    os.remove(model_weight_dir + f'/model_epoch_{i}.pt')

            checkpoint = torch.load(model_file)
            model.load_state_dict(checkpoint['model_state_dict'])

            print(f'Resuming training from epoch {epoch}')
            print(f'Loaded model weights from {model_file}')
        else:
            warnings.warn(f'No model weights for epoch {training_params["resume_training_epoch"]} found')
            print(f'Starting new training')
            epoch = 0
    else:
        print(f'Starting new training')
        epoch = 0

    return model, epoch

def check_available_device():
    """Check if GPU is available

    Returns:
    --------
        torch.device: device
    """

    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif platform == "darwin":    
            device = torch.device('mps') if torch.backends.mps.is_available() else torch.device('cpu')
    else:
        device = torch.device('cpu')
    print(f'Using device {device}')

    return device