import random
import argparse
import torch
import numpy as np
from torch.utils.tensorboard import SummaryWriter
from pandas import read_csv

from src.dataset import Mesh2PPMDataset, Mesh2PPMDataset_deprecated
from src.losses import CombinedLoss
from src.swin_transformer_v2 import SwinTransformerV2
from src.res_net import ResNet
from src.ppm_helpers import get_minimal_distances_for_batch, get_first_ppm_render_from_batch

# set seed
torch.manual_seed(0)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
random.seed(0)
np.random.seed(0)

def main(args):

    # MARK: - Parameters
    EPOCHS = args.epochs
    BATCH_SIZE = args.batch_size
    PARAMETERS_TO_ESTIMATE = args.parameters_to_estimate
    TRAIN_DATASET_PATH = args.train_data
    VAL_DATASET_PATH = args.val_data
    LOGGER_PATH = args.logdir
    DEPTH = args.depth
    VAL_FREQ = args.val_freq
    TRAIN_DATATSET_TYPE = args.train_dataset_type
    VAL_DATATSET_TYPE = args.val_dataset_type
    MODEL_ARCHITECTURE = args.model_architecture
    OPTIMIZER = args.optimizer
    SCHEDULER = args.scheduler

    DEVICE = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'

    if PARAMETERS_TO_ESTIMATE == 'all':
        ppm_params_to_estimate = [item[0] for item in read_csv('resources/PPM_params_all.csv', header=None).values]
    elif PARAMETERS_TO_ESTIMATE == 'location':
        ppm_params_to_estimate = [item[0] for item in read_csv('resources/PPM_params_location.csv', header=None).values]
    elif PARAMETERS_TO_ESTIMATE == 'rotation':
        ppm_params_to_estimate = [item[0] for item in read_csv('resources/PPM_params_rotation.csv', header=None).values]
    elif PARAMETERS_TO_ESTIMATE == 'scale':
        ppm_params_to_estimate = [item[0] for item in read_csv('resources/PPM_params_scale.csv', header=None).values]
    elif PARAMETERS_TO_ESTIMATE == 'shape_keys':
        ppm_params_to_estimate = [item[0] for item in read_csv('resources/PPM_params_shape_keys.csv', header=None).values]
    elif PARAMETERS_TO_ESTIMATE == 'location_rotation':
        ppm_params_to_estimate = [item[0] for item in read_csv('resources/PPM_params_location.csv', header=None).values]
        ppm_params_to_estimate += [item[0] for item in read_csv('resources/PPM_params_rotation.csv', header=None).values]
    else:
        raise ValueError(f'Unknown parameter set: {PARAMETERS_TO_ESTIMATE}')

    ppm_params_labels_full = [item[0] for item in read_csv('resources/PPM_params_default_v1.csv', header=None).values]
    ppm_params_location = [item[0] for item in read_csv('resources/PPM_params_location.csv', header=None).values]
    ppm_params_rotation = [item[0] for item in read_csv('resources/PPM_params_rotation.csv', header=None).values]
    ppm_params_scale = [item[0] for item in read_csv('resources/PPM_params_scale.csv', header=None).values]
    ppm_params_shape_keys = [item[0] for item in read_csv('resources/PPM_params_shape_keys.csv', header=None).values]

    # MARK: - Dataset    
    if TRAIN_DATATSET_TYPE == 'deprecated':
        train_dataset = Mesh2PPMDataset_deprecated(
            dataset_dir=TRAIN_DATASET_PATH,
            ppm_params_to_estimate_idx=[ppm_params_labels_full.index(x) for x in ppm_params_to_estimate],
            depth=DEPTH,
            return_point_cloud=False)
    else:
        train_dataset = Mesh2PPMDataset(
            dataset_dir=TRAIN_DATASET_PATH,
            ppm_params_to_estimate=ppm_params_to_estimate,
            depth=DEPTH,
            return_point_cloud=False)
    if VAL_DATATSET_TYPE == 'deprecated':
        val_dataset = Mesh2PPMDataset_deprecated(
            dataset_dir=VAL_DATASET_PATH,
            ppm_params_to_estimate_idx=[ppm_params_labels_full.index(x) for x in ppm_params_to_estimate],
            depth=DEPTH,
            return_point_cloud=False)
    else:
        val_dataset = Mesh2PPMDataset(
            dataset_dir=VAL_DATASET_PATH,
            ppm_params_to_estimate=ppm_params_to_estimate,
            depth=DEPTH,
            return_point_cloud=False)
    # MARK: - Data loader

    # set the seed for the data loader
    g = torch.Generator()
    g.manual_seed(0)
    def seed_worker(worker_id):
        worker_seed = torch.initial_seed() % 2**32
        np.random.seed(worker_seed)
        random.seed(worker_seed)

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        worker_init_fn=seed_worker,
        generator=g,
        shuffle=True,
        # num_workers=4
        )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        worker_init_fn=seed_worker,
        generator=g,
        shuffle=False,
        # num_workers=4
        )
    
    # MARK: - Model
    len_model_prediction = len(ppm_params_to_estimate) + len(ppm_params_rotation)//2 if 'rotation' in PARAMETERS_TO_ESTIMATE or PARAMETERS_TO_ESTIMATE == 'all' else len(ppm_params_to_estimate)

    if MODEL_ARCHITECTURE == 'SwinTransformer':
        model = SwinTransformerV2(
            img_size=256,
            in_chans=50 if DEPTH else 25,
            num_classes=len_model_prediction,
            window_size=8,
            depths = [2, 3, 2],
            num_heads = [32, 64, 128],
        ).to(DEVICE)
    elif MODEL_ARCHITECTURE == 'ResNet':
        model = ResNet(
            num_classes=len_model_prediction,
            in_channels=50 if DEPTH else 25,
            out_channels=32,
        ).to(DEVICE)
    else:
        raise ValueError(f'Unknown model architecture: {MODEL_ARCHITECTURE}')

    # MARK: - Loss function
    loss_fn = CombinedLoss(
        parameters_to_estimate=ppm_params_to_estimate,
        location_parameters=ppm_params_location,
        rotation_parameters=ppm_params_rotation,
        shape_keys_parameters=ppm_params_shape_keys,
        scale_parameters=ppm_params_scale)
    
    # MARK: - Optimizer
    if OPTIMIZER.lower() == 'adam':
        optimizer = torch.optim.Adam(model.parameters())
    elif OPTIMIZER.lower() == 'adamw':
        optimizer = torch.optim.AdamW(model.parameters())
    elif OPTIMIZER.lower() == 'sgd':
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    else:
        raise ValueError(f'Unknown optimizer: {OPTIMIZER}')

    # MARK: - Scheduler
    if SCHEDULER is None:
        scheduler = None
    elif SCHEDULER.lower() == 'cosineannealinglr':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=0.0001)

    # MARK: - Tensorboard
    writer = SummaryWriter(LOGGER_PATH)

    # MARK: - Training
    print('Starting training...')
    print(f'\tfor {EPOCHS} epochs')
    print(f'\twith batch size {BATCH_SIZE}')
    print(f'\testimating {PARAMETERS_TO_ESTIMATE} parameters')
    print(f'\tusing depth: {DEPTH}')
    print(f'\tusing device: {DEVICE}')
    print(f'\tthe training dataset is located at: {TRAIN_DATASET_PATH}')
    print(f'\tthe validation dataset is located at: {VAL_DATASET_PATH}')
    print(f'\tresults will be logged at: {LOGGER_PATH}')
    print(f'\tthe model has {sum([np.prod(p.size()) for p in filter(lambda p: p.requires_grad, model.parameters())])/1000000:1.4f} M parameters')

    for epoch in range(EPOCHS):
        print(f'Epoch: {epoch}')

        model.train()
        location_loss_overall = 0
        shape_keys_loss_overall = 0
        scale_loss_overall = 0
        rotation_loss_overall = 0
        loss_overall = 0

        location_val_loss_overall = 0
        shape_keys_val_loss_overall = 0
        scale_val_loss_overall = 0
        rotation_val_loss_overall = 0
        val_loss_overall = 0

        for batch_idx, batch in enumerate(train_loader):
            data = batch['input'].to(DEVICE)

            target = batch['parameters_target'].to(DEVICE)
            prediction = model(data)

            loss, location_loss, shape_keys_loss, scale_loss, rotation_loss = loss_fn(prediction, target)

            location_loss_overall += location_loss.item() if location_loss is not torch.nan else 0
            shape_keys_loss_overall += shape_keys_loss.item() if shape_keys_loss is not torch.nan else 0
            scale_loss_overall += scale_loss.item() if scale_loss is not torch.nan else 0
            rotation_loss_overall += rotation_loss.item() if rotation_loss is not torch.nan else 0
            loss_overall += loss.item()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                if batch_idx == 0:
                    min_distance, max_distance, mean_distance, median_distance = get_minimal_distances_for_batch(
                                                prediction=prediction.detach().cpu(),
                                                ground_truth=batch['parameters_target_full'].detach().cpu(),
                                                ppm_params_rotation=ppm_params_rotation if 'rotation' in PARAMETERS_TO_ESTIMATE.lower() or PARAMETERS_TO_ESTIMATE == 'all' else None,
                                                ppm_params_shape_keys=ppm_params_shape_keys if 'shape_keys' in PARAMETERS_TO_ESTIMATE.lower() or PARAMETERS_TO_ESTIMATE == 'all' else None,
                                                ppm_params_scale= ppm_params_scale if 'scale' in PARAMETERS_TO_ESTIMATE.lower() or PARAMETERS_TO_ESTIMATE == 'all' else None,
                                                ppm_params_location=ppm_params_location if 'location' in PARAMETERS_TO_ESTIMATE.lower() or PARAMETERS_TO_ESTIMATE == 'all' else None,
                                                ppm_params_labels_full=ppm_params_labels_full)
                    
                    writer.add_scalars('Distances/Train', {
                        'min': min_distance,
                        'max': max_distance,
                        'mean': mean_distance,
                        'median': median_distance
                        }, epoch)
                    
                    ppm_img, ppm_target_img = get_first_ppm_render_from_batch(
                                                prediction=prediction.detach().cpu(),
                                                ground_truth=batch['parameters_target_full'].detach().cpu(),
                                                ppm_params_rotation=ppm_params_rotation if 'rotation' in PARAMETERS_TO_ESTIMATE.lower() or PARAMETERS_TO_ESTIMATE == 'all' else None,
                                                ppm_params_shape_keys=ppm_params_shape_keys if 'shape_keys' in PARAMETERS_TO_ESTIMATE.lower() or PARAMETERS_TO_ESTIMATE == 'all' else None,
                                                ppm_params_scale= ppm_params_scale if 'scale' in PARAMETERS_TO_ESTIMATE.lower() or PARAMETERS_TO_ESTIMATE == 'all' else None,
                                                ppm_params_location=ppm_params_location if 'location' in PARAMETERS_TO_ESTIMATE.lower() or PARAMETERS_TO_ESTIMATE == 'all' else None,
                                                ppm_params_labels_full=ppm_params_labels_full)
                    
                    writer.add_image('Train/PPM', ppm_img, epoch, dataformats='HW')
                    writer.add_image('Train/PPM_target', ppm_target_img, epoch, dataformats='HW')

        if epoch % VAL_FREQ == 0:
            model.eval()
            with torch.no_grad():
                for batch_idx, batch in enumerate(val_loader):
                    data = batch['input'].to(DEVICE)

                    target = batch['parameters_target'].to(DEVICE)
                    prediction = model(data)

                    val_loss, location_val_loss, shape_keys_val_loss, scale_val_loss, rotation_val_loss = loss_fn(prediction, target)

                    location_val_loss_overall += location_val_loss.item() if location_val_loss is not torch.nan else 0
                    shape_keys_val_loss_overall += shape_keys_val_loss.item() if shape_keys_val_loss is not torch.nan else 0
                    scale_val_loss_overall += scale_val_loss.item() if scale_val_loss is not torch.nan else 0
                    rotation_val_loss_overall += rotation_val_loss.item() if rotation_val_loss is not torch.nan else 0
                    val_loss_overall += val_loss.item()

                    if batch_idx == 0:
                        min_distance, max_distance, mean_distance, median_distance = get_minimal_distances_for_batch(
                                                prediction=prediction.detach().cpu(),
                                                ground_truth=batch['parameters_target_full'].detach().cpu(),
                                                ppm_params_rotation=ppm_params_rotation if 'rotation' in PARAMETERS_TO_ESTIMATE.lower() or PARAMETERS_TO_ESTIMATE == 'all' else None,
                                                ppm_params_shape_keys=ppm_params_shape_keys if 'shape_keys' in PARAMETERS_TO_ESTIMATE.lower() or PARAMETERS_TO_ESTIMATE == 'all' else None,
                                                ppm_params_scale= ppm_params_scale if 'scale' in PARAMETERS_TO_ESTIMATE.lower() or PARAMETERS_TO_ESTIMATE == 'all' else None,
                                                ppm_params_location=ppm_params_location if 'location' in PARAMETERS_TO_ESTIMATE.lower() or PARAMETERS_TO_ESTIMATE == 'all' else None,
                                                ppm_params_labels_full=ppm_params_labels_full)
                        
                        writer.add_scalars('Distances/Val', {
                            'min': min_distance,
                            'max': max_distance,
                            'mean': mean_distance,
                            'median': median_distance
                            }, epoch)
                        
                        ppm_img, ppm_target_img = get_first_ppm_render_from_batch(
                                                prediction=prediction.detach().cpu(),
                                                ground_truth=batch['parameters_target_full'].detach().cpu(),
                                                ppm_params_rotation=ppm_params_rotation if 'rotation' in PARAMETERS_TO_ESTIMATE.lower() or PARAMETERS_TO_ESTIMATE == 'all' else None,
                                                ppm_params_shape_keys=ppm_params_shape_keys if 'shape_keys' in PARAMETERS_TO_ESTIMATE.lower() or PARAMETERS_TO_ESTIMATE == 'all' else None,
                                                ppm_params_scale= ppm_params_scale if 'scale' in PARAMETERS_TO_ESTIMATE.lower() or PARAMETERS_TO_ESTIMATE == 'all' else None,
                                                ppm_params_location=ppm_params_location if 'location' in PARAMETERS_TO_ESTIMATE.lower() or PARAMETERS_TO_ESTIMATE == 'all' else None,
                                                ppm_params_labels_full=ppm_params_labels_full)
                        
                        writer.add_image('Val/PPM', ppm_img, epoch, dataformats='HW')
                        writer.add_image('Val/PPM_target', ppm_target_img, epoch, dataformats='HW')


        print(f'\tLoss: {loss_overall / len(train_loader)}' + \
            (f'\n\tVal Loss: {val_loss_overall / len(val_loader)}' if epoch % VAL_FREQ == 0 else ''))

        if epoch % VAL_FREQ == 0:
            writer.add_scalars('Loss', {
                'train': loss_overall / len(train_loader),
                'val': val_loss_overall / len(val_loader),
            }, epoch)
            if 'location' in PARAMETERS_TO_ESTIMATE.lower() or PARAMETERS_TO_ESTIMATE == 'all':
                writer.add_scalars('Location Loss', {
                    'train': location_loss_overall / len(train_loader),
                    'val': location_val_loss_overall / len(val_loader),
                }, epoch)
            if 'shape_keys' in PARAMETERS_TO_ESTIMATE.lower() or PARAMETERS_TO_ESTIMATE == 'all':
                writer.add_scalars('Shape Keys Loss', {
                    'train': shape_keys_loss_overall / len(train_loader),
                    'val': shape_keys_val_loss_overall / len(val_loader),
                }, epoch)
            if 'scale' in PARAMETERS_TO_ESTIMATE.lower() or PARAMETERS_TO_ESTIMATE == 'all':
                writer.add_scalars('Scale Loss', {
                    'train': scale_loss_overall / len(train_loader),
                    'val': scale_val_loss_overall / len(val_loader),
                }, epoch)
            if 'rotation' in PARAMETERS_TO_ESTIMATE.lower() or PARAMETERS_TO_ESTIMATE == 'all':
                writer.add_scalars('Rotation Loss', {
                    'train': rotation_loss_overall / len(train_loader),
                    'val': rotation_val_loss_overall / len(val_loader),
                }, epoch)
        else:
            writer.add_scalars('Loss', {
                'train': loss_overall / len(train_loader),
            }, epoch)
            if 'location' in PARAMETERS_TO_ESTIMATE.lower() or PARAMETERS_TO_ESTIMATE == 'all':
                writer.add_scalars('Location Loss', {
                    'train': location_loss_overall / len(train_loader),
                }, epoch)
            if 'shape_keys' in PARAMETERS_TO_ESTIMATE.lower() or PARAMETERS_TO_ESTIMATE == 'all':
                writer.add_scalars('Shape Keys Loss', {
                    'train': shape_keys_loss_overall / len(train_loader),
                }, epoch)
            if 'scale' in PARAMETERS_TO_ESTIMATE.lower() or PARAMETERS_TO_ESTIMATE == 'all':
                writer.add_scalars('Scale Loss', {
                    'train': scale_loss_overall / len(train_loader),
                }, epoch)
            if 'rotation' in PARAMETERS_TO_ESTIMATE.lower() or PARAMETERS_TO_ESTIMATE == 'all':
                writer.add_scalars('Rotation Loss', {
                    'train': rotation_loss_overall / len(train_loader),
                }, epoch)

        if scheduler is not None:       
            scheduler.step()

        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None,
            'loss': loss_overall / len(train_loader),
            }, f'{LOGGER_PATH}/model_{epoch}.pth')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_data', type=str, required=True, help='Path to training dataset')
    parser.add_argument('--val_data', type=str, required=True, help='Path to validation dataset')
    parser.add_argument('--depth', type=bool, default=True, help='Whether to use depth images')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--parameters_to_estimate', type=str, default='all', help='Parameters to estimate')
    parser.add_argument('--logdir', type=str, required=True, help='Path to log directory')
    parser.add_argument('--val_freq', type=int, default=3, help='Validation frequency')
    parser.add_argument('--train_dataset_type', type=str, default='', help='Deprecated if old dataset is used')
    parser.add_argument('--val_dataset_type', type=str, default='', help='Deprecated if old dataset is used')
    parser.add_argument('--model_architecture', type=str, default='SwinTransformer', help='Model architecture (SwinTransformer or ResNet)')
    parser.add_argument('--optimizer', type=str, default='Adam', help='Optimizer (Adam, AdamW, SGD)')
    parser.add_argument('--scheduler', type=str, help='Scheduler (CosineAnnealingLR, None)')

    args = parser.parse_args()

    main(args)

