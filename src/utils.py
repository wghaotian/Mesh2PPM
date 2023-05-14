r"""Util funcitons."""
import os
import sys
from sys import platform
import warnings
from pandas import read_csv
import numpy as np
import toml
import torch
import torch.nn as nn
from tensorboardX import SummaryWriter
# from fvcore.nn import FlopCountAnalysis

from src.blender_helpers import Ear
from src.math_helpers import hausdorff_dist, angular_distance_of_normal_vectors_of_the_quaternions
from src.losses import CoVWeightingLoss, LinearCombinedLoss, QuatHyperLoss, GeodesicLoss6D, ALDE, MAPE
from src.model import ConvNeXt, ResNet, SwinTransformerV2

def normalize_batch(batch: torch.Tensor, ppm_params_labels: list) -> torch.Tensor:
    r"""Performs a parameter type dependent z-score normalization on the batch.
        NOTE: Rotation parameters are not normalized.

    Args:
        batch (torch.Tensor): Batch to be normalized.
        ppm_params_labels (list): List of labels for the parameters.

    Returns:
        torch.Tensor: Normalized batch.
    """

    location_index = [i for i, s in enumerate(ppm_params_labels) if 'Location' in s]
    scale_index = [i for i, s in enumerate(ppm_params_labels) if 'Scale' in s]
    shape_key_index = [i for i, s in enumerate(ppm_params_labels) if 'Shape_key' in s]

    if len(location_index) > 0:
        batch[:,location_index] = (batch[:,location_index] -
                                   torch.mean(batch[:,location_index])) /\
                                   torch.std(batch[:,location_index])
    if len(scale_index) > 0:
        batch[:,scale_index] = (batch[:,scale_index] -
                                torch.mean(batch[:,scale_index])) /\
                                torch.std(batch[:,scale_index])
    if len(shape_key_index) > 0:
        batch[:,shape_key_index] = (batch[:,shape_key_index] -
                                    torch.mean(batch[:,shape_key_index])) /\
                                    torch.std(batch[:,shape_key_index])

    return batch

class TensorboardLogger(object):
    r"""Class for logging to Tensorboard.

    Args:
        log_dir (str): Path to the directory where the logs will be saved.
    """

    def __init__(self, log_dir: str):
        self.writer = SummaryWriter(logdir=log_dir)
        self.step = 0

        phi_start = np.deg2rad(315)
        phi_end = np.deg2rad(225)

        radius = np.ones(25) * 145
        phi = np.linspace(phi_start,phi_end,5) # azimuth
        theta = np.linspace(np.deg2rad(50),np.deg2rad(-50),5) # elevation
        phi_theta = np.array(np.meshgrid(phi, theta)).T.reshape(-1,2)

        theta_m = np.concatenate((radius[:,np.newaxis],phi_theta), axis=1)

        x_position, y_position, z_position = \
            theta_m[:,0] * np.cos(theta_m[:,2]) * np.cos(theta_m[:,1]), \
            theta_m[:,0] * np.cos(theta_m[:,2]) * np.sin(theta_m[:,1]), \
            theta_m[:,0] * np.sin(theta_m[:,2])
        loc_cam = np.array([x_position, -y_position, z_position])
        self.loc_cam_ref = np.array([0, 72, 0])
        self.loc_cam = loc_cam + self.loc_cam_ref[:,np.newaxis]
        self.arg_res = 256
        self.ear_index_to_show = 12


    def add_ear_img(
        self,
        config: dict,
        prediction: torch.Tensor,
        target: torch.Tensor,
        dataset_type: str='train'):
        r"""Adds the ear image to the Tensorboard.

        Args:
            config (dict): Dictionary containing the configuration parameters.
            prediction (torch.Tensor): Tensor containing the predicted parameters.
            target (torch.Tensor): Tensor containing the target parameters.
            dataset_type (str): Type of the image to be logged.
                Can be either 'train' or 'validation'.
        """

        target_ppm_params_full = target['ppm_params_full'][0]

        predicted_ear = Ear()

        # set to target ppm params
        prediction_ppm_params = {config['ppm_params_labels_full'][i]:
                                target_ppm_params_full[i]
                                for i in range(len(config['ppm_params_labels_full']))}
        # now change the ones predicted by the NN
        for i in range(len(config['ppm_params_to_estimate'])):
            prediction_ppm_params[config['ppm_params_to_estimate'][i]] = prediction[0][i]
        predicted_ear.set_ppm_params(prediction_ppm_params)
        path_to_img, _ = predicted_ear.render(arg_res=self.arg_res,
                            cam_loc=self.loc_cam[:,self.ear_index_to_show],
                            cam_loc_ref=self.loc_cam_ref)
        prediction_img = predicted_ear.get_image(path_to_img)[0]

        self.writer.add_image(
                f'{dataset_type}/prediction',
                prediction_img,
                self.step,
                dataformats='HW'
            )
        self.writer.add_image(
                f'{dataset_type}/ground_truth',
                target['img'].cpu().numpy()[0][self.ear_index_to_show],
                self.step,
                dataformats='HW'
            )

        self.flush()

    def set_step(self, step: int = None):
        r"""Sets the step of the Tensorboard.

        Args:
            step (int): Step to be set.
        """

        if step is not None:
            self.step = step
        else:
            self.step += 1

    def update(self, head: str = 'scalar', step: int = None, **kwargs):
        r"""Updates the Tensorboard.

        Args:
            head (str): Head of the Tensorboard.
            step (int): Step to be set.
            **kwargs: Keyword arguments.
        """

        for key, value in kwargs.items():
            if value is None:
                continue
            if isinstance(value, torch.Tensor):
                value = value.item()
            assert isinstance(value, (float, int, dict))
            if isinstance(value, dict):
                self.writer.add_scalars(
                        head + "/" + key,
                        value,
                        self.step if step is None else step
                    )
            else:
                self.writer.add_scalar(
                        head + "/" + key,
                        value,
                        self.step if step is None else step
                    )

            self.flush()

    def flush(self):
        r"""Flushes the Tensorboard.
        """
        self.writer.flush()

    def log(self, config: dict, epoch: int, metrics_to_log: dict) -> None:
        r"""Logs the metrics to the Tensorboard.

        Args:
            config (dict): Dictionary containing the configuration parameters.
            epoch (int): Current epoch.
            metrics_to_log (dict): Dictionary containing the metrics to be logged.
        """

        self.update(head='Loss',Train=metrics_to_log['train_loss'],
            Train_VS_VAL={ 'Train' : metrics_to_log['train_loss'],
                'Validation' : metrics_to_log['val_loss'] }
                if epoch % config['training']['val_freq'] == 0 else None)

        if metrics_to_log.get('train_epoch_alphas') is not None:

            self.update(head='Alphas',
                    Train={'Alpha 1' : metrics_to_log['train_epoch_alphas'][0],
                        'Alpha 2' : metrics_to_log['train_epoch_alphas'][1],
                        'Alpha 3' : metrics_to_log['train_epoch_alphas'][2],
                        'Alpha 4' : metrics_to_log['train_epoch_alphas'][3],}
                    )

        if epoch % config['training']['val_freq'] == 0:
            
            if 'val_epoch_hausdorff_distance' in metrics_to_log:
                if config['log']['hausdorff_type'] == 'point':
                    val_epoch_hausdorff_distance = np.vstack(
                            metrics_to_log['val_epoch_hausdorff_distance']
                        )

                    self.update(head='Hausdorff Distance', Validation={
                            'Hausdorff Distance Min' : np.min(
                                    np.min(val_epoch_hausdorff_distance, axis=1)
                                ),
                            'Hausdorff Distance Max' : np.max(
                                np.max(val_epoch_hausdorff_distance, axis=1)
                                ),
                            'Hausdorff Distance Mean' : np.mean(np.mean(
                                val_epoch_hausdorff_distance, axis=1)
                                ),
                            'Hausdorff Distance Median' : np.median(
                                np.median(val_epoch_hausdorff_distance, axis=1)
                                ),
                            })
                else:
                    val_epoch_hausdorff_distance = np.hstack(val_epoch_hausdorff_distance)
                    self.update(head='Hausdorff Distance', Validation={
                            'Hausdorff Distance Min' : np.min(val_epoch_hausdorff_distance),
                            'Hausdorff Distance Max' : np.max(val_epoch_hausdorff_distance),
                            'Hausdorff Distance Mean' : np.mean(val_epoch_hausdorff_distance),
                            'Hausdorff Distance Median' : np.median(val_epoch_hausdorff_distance),
                        })
        if 'train_predictions' in metrics_to_log and 'train_targets' in metrics_to_log:
            train_predictions = np.concatenate(metrics_to_log['train_predictions'], axis=0)
            train_targets = np.concatenate(metrics_to_log['train_targets'], axis=0)

            log_dict = {param: np.mean(np.abs(train_predictions[:,i] - train_targets[:,i]))
                            for i, param in enumerate(config['ppm_params_to_estimate'])
                                if 'shape_key' in param.lower()}
            if len(log_dict) > 0:
                self.update(head='MAE Shape Keys', Train=log_dict)

            log_dict = {param: np.mean(np.abs(train_predictions[:,i] - train_targets[:,i]))
                            for i, param in enumerate(config['ppm_params_to_estimate'])
                                if 'location' in param.lower()}
            if len(log_dict) > 0:
                self.update(head='MAE Location', Train=log_dict)

            log_dict = {param: np.mean(np.abs(train_predictions[:,i] - train_targets[:,i]))
                            for i, param in enumerate(config['ppm_params_to_estimate'])
                            if 'scale' in param.lower()}
            if len(log_dict) > 0:
                self.update(head='MAE Scale', Train=log_dict)

            log_dict = {param[:-2]: np.mean(
                torch.rad2deg(
                    angular_distance_of_normal_vectors_of_the_quaternions(
                        torch.tensor(train_predictions[:,i:i+4]).unsqueeze(2).permute((2,1,0)),
                        torch.tensor(
                            train_targets[:,i:i+4]).unsqueeze(2).permute((2,1,0)))
                        ).numpy()*2*np.pi
                    )
                for i, param in enumerate(config['ppm_params_to_estimate'])
                    if (('rotation' in param.lower()) and ('_W' in param))}
            if len(log_dict) > 0:
                self.update(head='Angular Rotation Error', Train=log_dict)

            if epoch % config['training']['val_freq'] == 0:
                val_predictions = np.concatenate(metrics_to_log['val_predictions'], axis=0)
                val_targets = np.concatenate(metrics_to_log['val_targets'], axis=0)

                log_dict = {param: np.mean(np.abs(val_predictions[:,i] - val_targets[:,i]))
                    for i, param in enumerate(config['ppm_params_to_estimate'])
                        if 'shape_key' in param.lower()}
                if len(log_dict) > 0:
                    self.update(head='MAE Shape Keys', Validation=log_dict)

                log_dict = {param: np.mean(np.abs(val_predictions[:,i] - val_targets[:,i]))
                    for i, param in enumerate(config['ppm_params_to_estimate'])
                        if 'location' in param.lower()}
                if len(log_dict) > 0:
                    self.update(head='MAE Location', Validation=log_dict)

                log_dict = {param: np.mean(np.abs(val_predictions[:,i] - val_targets[:,i]))
                    for i, param in enumerate(config['ppm_params_to_estimate'])
                        if 'scale' in param.lower()}
                if len(log_dict) > 0:
                    self.update(head='MAE Scale', Validation=log_dict)

                log_dict = {param[:-2]: np.mean(
                    torch.rad2deg(angular_distance_of_normal_vectors_of_the_quaternions(
                        torch.tensor(val_predictions[:,i:i+4]).unsqueeze(2).permute((2,1,0)),
                        torch.tensor(
                            val_targets[:,i:i+4]).unsqueeze(2).permute((2,1,0)))
                        ).numpy()*2*np.pi)
                    for i, param in enumerate(config['ppm_params_to_estimate'])
                        if (('rotation' in param.lower()) and ('_W' in param))}
                if len(log_dict) > 0:
                    self.update(head='Angular Rotation Error', Validation=log_dict)


def calc_hausdorff(config: dict, target: np.ndarray, prediction: np.ndarray,
                   hausdorff_type: str = 'gen') -> float:
    r"""Calculates the Hausdorff distance between the target and the prediction.

    Args:
        config (dict): The config object.
        target (np.ndarray): The target point cloud.
        prediction (np.ndarray): The predicted point cloud.
        hausdorff_type (str): The type of Hausdorff distance to calculate.
            Can be 'gen' for general, 'point' for point-to-point
            or 'point' for point-wise directed Hausdorff distance.

    Returns:
        float: The Hausdorff distance.
    """
    target_pt_clouds = target['pt_cloud']
    target_ppm_params_full = target['ppm_params_full']

    if hausdorff_type == 'point':
        out = []
    else:
        out = np.zeros(prediction.shape[0])

    for prediction_i in range(prediction.shape[0]):
        predicted_ear = Ear()
        # set to target ppm params
        prediction_ppm_params = {
                config['ppm_params_labels_full'][i]: target_ppm_params_full[prediction_i][i]
                for i in range(len(config['ppm_params_labels_full']))
            }
        # now change the ones predicted by the NN
        for i in range(len(config['ppm_params_to_estimate'])):
            prediction_ppm_params[config['ppm_params_to_estimate'][i]] = prediction[0][i]
        predicted_ear.set_ppm_params(prediction_ppm_params)
        prediction_pt_cloud = predicted_ear.get_pc()

        dist = hausdorff_dist(
            prediction_pt_cloud,
            target_pt_clouds[prediction_i].numpy(),
            hausdorff_type)
        if hausdorff_type == 'point':
            out.append(dist)
        else:
            out[prediction_i] = dist
    if hausdorff_type == 'point':
        out = np.stack(out, axis=0)

    return out


def save_model(output_dir: str, epoch: int, model: torch.nn.Module,
    log_metrics: dict, optimizer: torch.optim.Optimizer, label_list: list, loss_fct_type: str):
    r"""Saves a model checkpoint.

    Args:
        output_dir (str): The path to the output directory.
        epoch (int): The current epoch.
        model (torch.nn.Module): The model to save.
        log_metrics (dict): The metrics to save.
        optimizer (torch.optim.Optimizer): The optimizer to save.
        label_list (list): The list of labels.
        loss_fct_type (str): The loss function type.
    """

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    checkpoint_path = f'{output_dir}/checkpoint-{str(epoch)}.pth'
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': epoch,
        'log_metrics': log_metrics,
        'label_list': label_list,
        'loss_fct_type': loss_fct_type,
        }, checkpoint_path)


def load_config(config_path: str) -> dict:
    r"""Loads a config file and returns a dictionary containing the config values.

    Args:
        config_path (str): The path to the config file.

    Returns:
        dict: A dictionary containing the config values.
    """

    if not os.path.isdir(config_path):
        print("Invalid path to model directory")
        sys.exit(1)

    if not os.path.exists(config_path + '/config.toml'):
        print(f"Config file not found in directory {config_path}")
        sys.exit(1)

    with open(config_path + '/config.toml', encoding="utf8") as config_file:
        config = toml.load(config_file)
        print(f"Loaded config file from {config_path}" )

    config['training']['general_results_dir'] = config_path
    config['training']['model_dir'] = config_path + '/model_weights'
    config['training']['log_dir'] = config_path + '/logs'

    config['ppm_params_labels_full'] = read_csv('./resources/PPM_params_default_v1.csv',
        header=None).iloc[:,0].values
    config['ppm_params_labels_full'] = [i for i in config['ppm_params_labels_full'].tolist()]
    config['ppm_params_to_estimate'] = read_csv(
            f"resources/{config['model']['params']['estimate_params']}.csv",
            header=None
        ).values
    config['ppm_params_to_estimate'] = [i[0] for i in config['ppm_params_to_estimate'].tolist()]

    if 'num_in_chan' not in config['model']['params']:
        print('Warning: num_in_chan not set in model params, default is 25.')
        config['model']['params']['num_in_chan'] = 25
    elif config['model']['params']['use_depth'] and config['model']['params']['num_in_chan'] == 25:
        print('Warning: num_in_chan was set to 50 to account for depth images.')
        config['model']['params']['num_in_chan'] = 50

    if 'log' not in config:
        config['log'] = {}
    if 'hausdorff_type' not in config['log']:
        config['log']['hausdorff_type'] = 'point'

    return config

def initialize_scheduler(
    optimizer: torch.optim.Optimizer,
    config: dict,
    start_epoch:int=0) -> torch.optim.lr_scheduler:
    r"""Initialize scheduler

    Args:
        config (dict): config
        optimizer (torch.optim.Optimizer): optimizer

    Returns:
        torch.optim.lr_scheduler: scheduler
    """

    scheduler_type = config['scheduler']['type'].lower()
    if scheduler_type == 'steplr':
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer,**config['scheduler']['params'])
    elif scheduler_type == 'cosineannealinglr':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,**config['scheduler']['params'])
    else:
        raise NotImplementedError(f'scheduler {scheduler_type} is not implemented')

    if start_epoch > 0:
        scheduler.last_epoch = start_epoch - 1

    return scheduler

def initialize_optimizer(
    model: nn.Module,
    config: dict,
    start_epoch:int=0) -> torch.optim.Optimizer:
    r"""Initialize optimizer

    Args:
        config (dict): config
        model (torch.nn.Module): model

    Returns:
        torch.optim.Optimizer: optimizer
    """

    optizer_type = config['optimizer']['type'].lower()
    if optizer_type == 'adam':
        optimizer = torch.optim.Adam(model.parameters(),**config['optimizer']['params'])
    elif optizer_type == 'adamw':
        optimizer = torch.optim.AdamW(model.parameters(),**config['optimizer']['params'])
    elif optizer_type == 'sgd':
        optimizer = torch.optim.SGD(model.parameters(),**config['optimizer']['params'])
    else:
        raise NotImplementedError(f'optimizer {optizer_type} is not implemented')

    if start_epoch > 0:
        checkpoint = torch.load(config['training']['model_dir'] + f'/checkpoint-{start_epoch}.pth')
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    return optimizer

def initialize_loss(config: dict, device: torch.device) -> torch.nn.Module:
    r"""Initializes the loss function.

    Args:
        config (dict): The configuration.
        device (torch.device): The device.

    Returns:
        torch.nn.Module: The loss function.
    """

    if config['loss']['type'] == 'cov_weighting':
        loss = CoVWeightingLoss(device,
                            config['ppm_params_to_estimate'],
                            'huber',
                            'quat_hyper',
                            '',
                            1)

    elif config['loss']['type'] == 'cov_weighting_penalized':
        loss = CoVWeightingLoss(device,
                            config['ppm_params_to_estimate'],
                            'huber',
                            'quat_hyper_penalized',
                            '',
                            1)

    elif config['loss']['type'] == 'combined':
        loss = LinearCombinedLoss(device,
                    config['ppm_params_to_estimate'],
                    'huber',
                    'quat_hyper')

    elif config['loss']['type'] == 'combined_penalized':
        loss = LinearCombinedLoss(device,
                    config['ppm_params_to_estimate'],
                    'huber',
                    'quat_hyper_penalized')

    elif config['loss']['type'] == 'quat_hyper':
        loss = QuatHyperLoss()

    elif config['loss']['type'] == 'ALDE':
        loss = ALDE()
    
    elif config['loss']['type'] == 'MAPE':
        loss = MAPE()

    elif config['loss']['type'] == 'MSE':
        loss = torch.functional.F.mse_loss

    elif config['loss']['type'] == 'MAE':
        loss = torch.functional.F.l1_loss

    elif config['loss']['type'] == 'GeodesicLoss6D':
        loss = GeodesicLoss6D()
    else:
        raise NotImplementedError(f'Loss function {config["loss"]["type"]} is not implemented')

    return loss

def initialize_model(device, config: dict, load_weights:bool=False) -> tuple:
    r"""Initialize model

    Args:
        device (torch.device): device
        config (dict): config

    Returns:
        torch.nn.Module: model
        int: start epoch
    """

    model_type = config['model']['description']['type'].lower()
    csv_file = f'resources/{config["model"]["params"]["estimate_params"]}.csv'
    num_ppm_params = len(read_csv(csv_file, header=None).values)

    if model_type in ['resnet', 'sonicom_cnn3_zhou2021']:
        model = ResNet(config)
    elif 'convnext' in model_type:
        if model_type == 'convnext-t-small': # small variant as used for Forum Acusticum proceedings paper (Pausch et al., 2023)
            model = ConvNeXt(
                in_chans=config['model']['params']['num_in_chan'],
                num_ppm_params=num_ppm_params,
                depths=[18,18,36],
                dims=[32,64,128],
            )
        if model_type == 'convnext-t':
            model = ConvNeXt(
                in_chans=config['model']['params']['num_in_chan'],
                num_ppm_params=num_ppm_params,
                depths=[3,3,9,3],
                dims=[96,192,384,768],
            )
        elif model_type == 'convnext-s':
            model = ConvNeXt(
                in_chans=config['model']['params']['num_in_chan'],
                num_ppm_params=num_ppm_params,
                depths=[3,3,27,3],
                dims=[96,192,384,768],
            )
        elif model_type == 'convnext-b':
            model = ConvNeXt(
                in_chans=config['model']['params']['num_in_chan'],
                num_ppm_params=num_ppm_params,
                depths=[3,3,27,3],
                dims=[128,256,512,1024],
            )
        elif model_type == 'convnext-l':
            model = ConvNeXt(
                in_chans=config['model']['params']['num_in_chan'],
                num_ppm_params=num_ppm_params,
                depths=[3,3,27,3],
                dims=[192,384,768,1536],
            )
        elif model_type == 'convnext-xl':
            model = ConvNeXt(
                in_chans=config['model']['params']['num_in_chan'],
                num_ppm_params=num_ppm_params,
                depths=[3,3,27,3],
                dims=[256,512,1024,2048],
            )
    elif 'swintransformerv2' in model_type:
        if model_type == 'swintransformerv2':
            model = SwinTransformerV2(
                config=config,
                device=device,
                img_size=256,
                in_chans=config['model']['params']['num_in_chan'],
                num_classes=num_ppm_params,
                window_size=config['model']['params']['window_size'],
                # depths = [2, 6, 2],
                # num_heads = [96, 192, 384],
            )
        elif model_type == 'swintransformerv2-small': # small variant as used for Forum Acusticum proceedings paper (Pausch et al., 2023)
            model = SwinTransformerV2(
                config=config,
                device=device,
                img_size=256,
                in_chans=config['model']['params']['num_in_chan'],
                num_classes=num_ppm_params,
                window_size=config['model']['params']['window_size'],
                depths = [2, 3, 2],
                num_heads = [32, 64, 128],
            )
    else:
        raise NotImplementedError(f'model {model_type} is not implemented')


    print('-'*44)
    print("Model's state_dict:")
    print('-'*44)

    model_info = model.state_dict().copy()

    for param_tensor in model_info:
        print(f'{param_tensor} {str(model_info[param_tensor].size())}')
    print('-'*44)
    print('-'*44)
    print(f'The model has \
        {sum(p.numel() for p in model.parameters() if p.requires_grad):,} trainable parameters')
    print(f'The model has \
        {sum(p.numel() for p in model.parameters()if not p.requires_grad):,} \
        non trainable parameters')
    print(f'The model has {sum(p.numel() for p in model.parameters()):,} total parameters')
    print('-'*44)

    # print('Model FLOPS: ', FlopCountAnalysis(model[0]
    #                                          if type(model)==tuple
    #                                          else model,
    #                                          torch.zeros((
    #                                                     1,
    #                                                     config['model']['params']['num_in_chan'],
    #                                                     256,
    #                                                     256)
    #                                                 )
    #                                              ).total()
    #                                         )

    if load_weights:
        if 'load_model_epoch_weights' in config['model']:
            model, start_epoch = load_model_weights(model, config)
        else:
            start_epoch = 0
            print('No model weights found, starting from scratch')
            print('make sure to set load_model_epoch_weights in config.toml \
                in model node if you want to resume training')
    else:
        start_epoch = 0

    return model, start_epoch


def load_model_weights(model: nn.Module, params: dict) -> tuple:
    r"""Load model weights

    Args:
        training_params (dict): training parameters
        model_weight_dir (str): model weight directory

    Returns:
        tuple(nn.model, int): model, epoch
    """
    if os.path.exists(params['training']['model_dir']):
        trained_models = os.listdir(params['training']['model_dir'])
        if len(trained_models) < params['model']['load_model_epoch_weights']:
            warnings.warn(f'No model weights for epoch \
                {params["model"]["load_model_epoch_weights"]} found')
            model_file = params['model']['model_dir'] + f'/checkpoint-{len(trained_models)}.pth'
            epoch = len(trained_models)
        else:
            model_file = params['training']['model_dir'] + \
                f'/checkpoint-{params["model"]["load_model_epoch_weights"]}.pth'
            epoch = params["model"]['load_model_epoch_weights']

        checkpoint = torch.load(model_file, map_location=torch.device('cpu'))
        model.load_state_dict(checkpoint['model_state_dict'])

        print(f'Loaded model weights from {model_file}')
    else:
        warnings.warn(f'No model weights for epoch \
            {params["model"]["load_model_epoch_weights"]} found')
        print('No weights loaded.')
        epoch = 0

    return model, epoch


def check_available_device() -> torch.device:
    r"""Check if GPU is available

    Returns:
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


def export_to_onnx(model, model_weight_file, output, model_output_path="model.onnx"):
    model.load_state_dict(torch.load(model_weight_file ,map_location=torch.device('cpu'))['model_state_dict'])
    model.eval()
    torch.onnx.export(model,
                    output,
                    model_output_path,
                    input_names = ['input'],   # the model's input names
                    output_names = ['output'], # the model's output names
                    dynamic_axes={'input' : {0 : 'batch_size'},
                                    'output' : {0 : 'batch_size'}})
