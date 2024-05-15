#----------------------------------------------------------------------------------------------------
# code for GradNorm is taken from following GitHub repo: https://github.com/brianlan/pytorch-grad-norm
#-----------------------------------------------------------------------------------------------------
import random
import argparse
import torch
import numpy as np
from torch.utils.tensorboard import SummaryWriter
from bezierppm import BezierPPM

from src.dataset import Mesh2PPMDataset
from src.losses import CombinedLoss
from src.swin_transformer_v2 import SwinTransformerV2
from src.earlystopping import EarlyStopping
from src.ppm_helpers import get_first_ppm_render_from_batch

# set seed
torch.manual_seed(0)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
random.seed(0)
np.random.seed(0)


def main(args):

    # MARK: - Parameters
    MODEL_CONFIGURATION = args.model_configuration
    MODEL_HEAD_CONFIGURATION = args.model_head_configuration
    MODEL_WINDOW_SIZE = args.model_window_size
    EPOCHS = args.epochs
    BATCH_SIZE = args.batch_size
    PARAMETERS_TO_ESTIMATE = args.parameters_to_estimate
    TRAIN_DATASET_PATH = args.train_data
    VAL_DATASET_PATH = args.val_data
    LOGGER_PATH = args.logdir
    DEPTH = args.depth
    NUM_CAM_VIEWS = args.num_cam_views
    VAL_FREQ = args.val_freq
    SCHEDULER = args.scheduler
    LEARNING_RATE = args.learning_rate
    LEARNING_RATE_ROTATION = args.learning_rate_rotation
    WEIGHT_DECAY = args.weight_decay
    MODEL_PATH = args.model_path
    WAY_TO_COMBINE_LOSS = args.way_to_combine_loss
    ALPHA = args.alpha_GradNorm


    #Early Stopping
    val_loss_history = np.array([])

    EarlyStop = EarlyStopping(args.early_stop_method,
                              args.early_stop_max_epochs,
                              args.patience,
                              args.min_slope,
                              args.min_delta)


    DEVICE = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'

    ppm_full = list(BezierPPM().get_parameter_dict().keys())
    if PARAMETERS_TO_ESTIMATE.lower() == 'all':
        ppm_params_to_estimate = [item for item in ppm_full]
    elif PARAMETERS_TO_ESTIMATE.lower() == 'all_local':
        ppm_params_to_estimate = [item for item in ppm_full if 'Parent' not in item]
    elif PARAMETERS_TO_ESTIMATE.lower() == 'all_global':
        ppm_params_to_estimate = [item for item in ppm_full if 'Parent' in item]
    else:
        raise Exception('Invalid parameter type. Must be one of: all, all_local, all_global')

    ppm_params_location = [item for item in ppm_params_to_estimate if 'Location' in item]
    ppm_params_rotation = [item for item in ppm_params_to_estimate if 'Rotation' in item]
    ppm_params_scale = [item for item in ppm_params_to_estimate if 'Scale' in item]
    ppm_params_shape_keys = [item for item in ppm_params_to_estimate if 'Shape_key' in item]

    # MARK: - Dataset
    train_dataset = Mesh2PPMDataset(
        dataset_dir=TRAIN_DATASET_PATH,
        ppm_params_to_estimate=ppm_params_to_estimate,
        depth=DEPTH,
        num_cam_views=NUM_CAM_VIEWS)

    val_dataset = Mesh2PPMDataset(
        dataset_dir=VAL_DATASET_PATH,
        ppm_params_to_estimate=ppm_params_to_estimate,
        depth=DEPTH,
        num_cam_views=NUM_CAM_VIEWS)

    # MARK: - Data loader
    # set the seed for the data loader
    g = torch.Generator()
    g.manual_seed(0)

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        generator=g,
        shuffle=True,
        )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        generator=g,
        shuffle=False,
        )

    # MARK: - Model
    len_model_prediction = len(ppm_params_to_estimate) + len(ppm_params_rotation)//2 \
        if 'rotation' in PARAMETERS_TO_ESTIMATE or 'all' in PARAMETERS_TO_ESTIMATE else len(ppm_params_to_estimate)

    if MODEL_CONFIGURATION == 'Swin-XT':
        if MODEL_HEAD_CONFIGURATION == 'default':
            model = SwinTransformerV2(
                img_size=256,
                in_chans=2*NUM_CAM_VIEWS if DEPTH else NUM_CAM_VIEWS,
                num_classes=len_model_prediction,
                window_size=MODEL_WINDOW_SIZE,
                depths = [2, 3, 2],
                num_heads = [4, 8, 16],
                weights = torch.tensor(np.ones(7)) if PARAMETERS_TO_ESTIMATE == 'all' else torch.tensor(np.ones(4)) if PARAMETERS_TO_ESTIMATE == 'all_local' else torch.tensor(np.ones(3))
            ).to(DEVICE)
        elif MODEL_HEAD_CONFIGURATION == 'increased':
            model = SwinTransformerV2(
                img_size=256,
                in_chans=2*NUM_CAM_VIEWS if DEPTH else NUM_CAM_VIEWS,
                num_classes=len_model_prediction,
                window_size=MODEL_WINDOW_SIZE,
                depths = [2, 3, 2],
                num_heads = [32, 64, 128],
                weights = torch.tensor(np.ones(7)) if PARAMETERS_TO_ESTIMATE == 'all' else torch.tensor(np.ones(4)) if PARAMETERS_TO_ESTIMATE == 'all_local' else torch.tensor(np.ones(3))
            ).to(DEVICE)
    elif MODEL_CONFIGURATION == 'Swin-T':
        if MODEL_HEAD_CONFIGURATION == 'default':
            model = SwinTransformerV2(
                img_size=256,
                in_chans=2*NUM_CAM_VIEWS if DEPTH else NUM_CAM_VIEWS,
                num_classes=len_model_prediction,
                window_size=MODEL_WINDOW_SIZE,
                depths = [2, 2, 6, 2],
                num_heads = [4, 8, 16, 32],
                weights = torch.tensor(np.ones(7)) if PARAMETERS_TO_ESTIMATE == 'all' else torch.tensor(np.ones(4)) if PARAMETERS_TO_ESTIMATE == 'all_local' else torch.tensor(np.ones(3))
            ).to(DEVICE)
        elif MODEL_HEAD_CONFIGURATION == 'increased':
            model = SwinTransformerV2(
                img_size=256,
                in_chans=2*NUM_CAM_VIEWS if DEPTH else NUM_CAM_VIEWS,
                num_classes=len_model_prediction,
                window_size=MODEL_WINDOW_SIZE,
                depths = [2, 2, 6, 2],
                num_heads = [16, 32, 64, 128],
                weights = torch.tensor(np.ones(7)) if PARAMETERS_TO_ESTIMATE == 'all' else torch.tensor(np.ones(4)) if PARAMETERS_TO_ESTIMATE == 'all_local' else torch.tensor(np.ones(3))
            ).to(DEVICE)
    else:
        raise Exception('Invalid model configuration. Must be one of: Swin-XT, Swin-T')

    if MODEL_PATH is not None:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device(DEVICE))['model_state_dict'])
        print(f'Loaded model from {MODEL_PATH} to restart training...')

    # MARK: - Loss function
    loss_fn = CombinedLoss(
        parameters_to_estimate=ppm_params_to_estimate,
        location_parameters=ppm_params_location,
        rotation_parameters=ppm_params_rotation,
        shape_keys_parameters=ppm_params_shape_keys,
        scale_parameters=ppm_params_scale,
        way_to_combine_loss=WAY_TO_COMBINE_LOSS,
        parameters_to_estimate_type=PARAMETERS_TO_ESTIMATE)
    # MARK: - Optimizer
    optimizer = torch.optim.AdamW(model.parameters(),
                                lr=LEARNING_RATE,
                                weight_decay=WEIGHT_DECAY)
    
    optimizer_rotation = torch.optim.AdamW(model.parameters(),
                                lr=LEARNING_RATE_ROTATION,
                                weight_decay=WEIGHT_DECAY)

    if MODEL_PATH is not None:
        optimizer.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device(DEVICE))['optimizer_state_dict'])
        optimizer_rotation.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device(DEVICE))['optimizer_rotation_state_dict'])

    # MARK: - Scheduler
    if SCHEDULER == 'None':
        scheduler = None
    elif SCHEDULER.lower() == 'cosineannealinglr':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
        scheduler_rotation = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_rotation, T_max=EPOCHS)

        if MODEL_PATH is not None:
            scheduler.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device(DEVICE))['scheduler_state_dict'])
            scheduler_rotation.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device(DEVICE))['scheduler_rotation_state_dict'])

    # MARK: - Tensorboard
    writer = SummaryWriter(LOGGER_PATH)

    # MARK: - Training
    if MODEL_PATH is not None:
        epoch = torch.load(MODEL_PATH)['epoch']
        print(f'Continuing training from epoch {torch.load(MODEL_PATH)["epoch"]} for {EPOCHS - epoch} epochs...')
    else:
        epoch = 0
        print(f'Starting training for {EPOCHS} epochs...')

    print(f'\twith {MODEL_CONFIGURATION} model configuration')
    print(f'\twith {MODEL_HEAD_CONFIGURATION} number of heads in the model')
    print(f'\twith window size {MODEL_WINDOW_SIZE}')
    print(f'\twith learning rate {LEARNING_RATE}')
    print(f'\twith learning rate for rotation {LEARNING_RATE_ROTATION}')
    print(f'\twith weight decay {WEIGHT_DECAY}')
    print(f'\twith scheduler {SCHEDULER}')
    print(f'\twith batch size {BATCH_SIZE}')
    print(f'\testimating {PARAMETERS_TO_ESTIMATE} parameters')
    print(f'\tusing {NUM_CAM_VIEWS} camera views')
    print(f'\tusing depth: {DEPTH}')
    print(f'\tusing device: {DEVICE}')
    print(f'\tthe training dataset is located at: {TRAIN_DATASET_PATH}')
    print(f'\tthe validation dataset is located at: {VAL_DATASET_PATH}')
    print(f'\tresults will be logged in: {LOGGER_PATH}')
    print(f'\tthe model has {sum([np.prod(p.size()) for p in filter(lambda p: p.requires_grad, model.parameters())])/1000000:1.4f} M parameters')
    print(f'\tthe model has {model.flops()/1000000000:1.4f} GFLOPs')
    if loss_fn.__class__.__name__ == 'CombinedLoss':
        print(f"\tway to combine loss is {WAY_TO_COMBINE_LOSS}")
    if WAY_TO_COMBINE_LOSS == "GradNorm":
        print(f"\talpha for GradNorm is {ALPHA}\n")


    while epoch < EPOCHS:
        print(f'Epoch: {epoch}')

        model.train()
        location_loss_global_overall = 0
        location_loss_overall = 0
        shape_keys_loss_overall = 0
        scale_loss_global_overall = 0
        scale_loss_overall = 0
        rotation_loss_global_overall = 0
        rotation_loss_overall = 0
        loss_overall = 0

        location_val_loss_global_overall = 0
        location_val_loss_overall = 0
        shape_keys_val_loss_overall = 0
        scale_val_loss_global_overall = 0
        scale_val_loss_overall = 0
        rotation_val_loss_global_overall = 0
        rotation_val_loss_overall = 0
        val_loss_overall = 0


        for batch_idx, batch in enumerate(train_loader):
            data = batch['input'].to(DEVICE)
            target = batch['parameters_target'].to(DEVICE)

            prediction = model(data)

            loss, location_loss, shape_keys_loss, scale_loss, rotation_loss, location_global_loss, scale_global_loss, rotation_global_loss = loss_fn(target, prediction, model.weights)
            
            task_loss = [location_loss, shape_keys_loss, scale_loss, rotation_loss] if PARAMETERS_TO_ESTIMATE in ['all_local', 'all'] else []
            if PARAMETERS_TO_ESTIMATE in ['all_global', 'all']:
                task_loss += [location_global_loss, scale_global_loss, rotation_global_loss]
            task_loss = torch.stack(task_loss)
            
            if epoch == 0 or (epoch == torch.load(MODEL_PATH)['epoch'] if MODEL_PATH is not None else False):
                initial_task_loss = task_loss.data.cpu().numpy()

            location_loss_global_overall += location_global_loss.item() if location_global_loss is not torch.nan else 0
            location_loss_overall += location_loss.item() if location_loss is not torch.nan else 0
            shape_keys_loss_overall += shape_keys_loss.item() if shape_keys_loss is not torch.nan else 0
            scale_loss_global_overall += scale_global_loss.item() if scale_global_loss is not torch.nan else 0
            scale_loss_overall += scale_loss.item() if scale_loss is not torch.nan else 0
            rotation_loss_global_overall += rotation_global_loss.item() if rotation_global_loss is not torch.nan else 0
            rotation_loss_overall += rotation_loss.item() if rotation_loss is not torch.nan else 0

            loss_overall += loss.item()
            
            optimizer.zero_grad()
            optimizer_rotation.zero_grad()
            
            loss.backward(retain_graph=True)

            if WAY_TO_COMBINE_LOSS == "GradNorm":

                # set gradients of weights to zero
                model.weights.grad.data = model.weights.grad.data * 0.0

                #  get layer of shared weights
                W = model.get_last_shared_layer()

                # get the gradient norm for each task
                norms = []
                for i in range(len(model.weights)):

                    # gradient of task loss with respect to the shared parameters
                    gygw = torch.autograd.grad(task_loss[i], W.parameters(), retain_graph=True)

                    # compute the norm
                    norms.append(torch.norm(torch.mul(model.weights[i], gygw[0])))

                norms = torch.stack(norms)

                # compute the inverse training rate
                loss_ratio = task_loss.data.cpu().numpy() / initial_task_loss
                inverse_train_rate = loss_ratio / np.mean(loss_ratio)

                # compute the mean norm
                mean_norm = np.mean(norms.data.cpu().numpy())

                # compute the GradNorm loss
                EPSILON = 1e-7
                constant_term = torch.tensor(mean_norm * ((inverse_train_rate + EPSILON) ** ALPHA), requires_grad=False)
                constant_term = constant_term.to(DEVICE)
                grad_norm_loss = torch.sum(torch.abs(norms - constant_term))

                # compute the gradient for the weights
                model.weights.grad = torch.autograd.grad(grad_norm_loss, model.weights)[0]

            optimizer.step()
            optimizer_rotation.step()

            if batch_idx == 0:
                ppm_img, ppm_target_img = get_first_ppm_render_from_batch(prediction.clone().detach().cpu(),
                    batch['parameters_target_full'].clone().detach().cpu(),
                    ppm_params_location=ppm_params_location,
                    ppm_params_rotation=ppm_params_rotation,
                    ppm_params_scale=ppm_params_scale,
                    ppm_params_shape_keys=ppm_params_shape_keys,
                    ppm_params_labels_full=ppm_full,
                    ppm_params_to_estimate=PARAMETERS_TO_ESTIMATE
                )

                writer.add_image('Train/PPM', ppm_img, epoch, dataformats='HW')
                writer.add_image('Train/PPM_target', ppm_target_img, epoch, dataformats='HW')


        normalize_coeff = len(task_loss) / torch.sum(model.weights.data, dim = 0)
        model.weights.data = model.weights.data * normalize_coeff

        if epoch % VAL_FREQ == 0:
            model.eval()
            with torch.no_grad():
                for batch_idx, batch in enumerate(val_loader):
                    data = batch['input'].to(DEVICE)

                    target = batch['parameters_target'].to(DEVICE)
                    prediction = model(data)

                    val_loss, location_val_loss, shape_keys_val_loss, scale_val_loss, rotation_val_loss, location_global_val_loss, scale_global_val_loss, rotation_global_val_loss = loss_fn(target, prediction, model.weights)

                    location_val_loss_global_overall += location_global_val_loss.item() if location_global_val_loss is not torch.nan else 0
                    location_val_loss_overall += location_val_loss.item() if location_val_loss is not torch.nan else 0
                    shape_keys_val_loss_overall += shape_keys_val_loss.item() if shape_keys_val_loss is not torch.nan else 0
                    scale_val_loss_global_overall += scale_global_val_loss.item() if scale_global_val_loss is not torch.nan else 0
                    scale_val_loss_overall += scale_val_loss.item() if scale_val_loss is not torch.nan else 0
                    rotation_val_loss_global_overall += rotation_global_val_loss.item() if rotation_global_val_loss is not torch.nan else 0
                    rotation_val_loss_overall += rotation_val_loss.item() if rotation_val_loss is not torch.nan else 0
                    val_loss_overall += val_loss.item()

                    if batch_idx == 0:
                        ppm_img, ppm_target_img = get_first_ppm_render_from_batch(prediction.clone().detach().cpu(),
                            batch['parameters_target_full'].clone().detach().cpu(),
                            ppm_params_location=ppm_params_location,
                            ppm_params_rotation=ppm_params_rotation,
                            ppm_params_scale=ppm_params_scale,
                            ppm_params_shape_keys=ppm_params_shape_keys,
                            ppm_params_labels_full=ppm_full,
                            ppm_params_to_estimate=PARAMETERS_TO_ESTIMATE
                        )

                        writer.add_image('Val/PPM', ppm_img, epoch, dataformats='HW')
                        writer.add_image('Val/PPM_target', ppm_target_img, epoch, dataformats='HW')


                #Early Stopping
                val_loss_history = np.append(val_loss_history, val_loss_overall)
                if EarlyStop.active():
                    if EarlyStop.evaluate(val_loss_history):
                        break

        print(f'\tLoss: {loss_overall / len(train_loader)}' + \
            (f'\n\tVal Loss: {val_loss_overall / len(val_loader)}' if epoch % VAL_FREQ == 0 else ''))

        if WAY_TO_COMBINE_LOSS == "GradNorm":
            if PARAMETERS_TO_ESTIMATE == 'all':
                weights_correct_tensorboard = model.weights
            elif PARAMETERS_TO_ESTIMATE == 'all_local':
                weights_correct_tensorboard = np.ones(7)
                weights_correct_tensorboard[0] = model.weights[0]
                weights_correct_tensorboard[1] = model.weights[1]
                weights_correct_tensorboard[2] = model.weights[2]
                weights_correct_tensorboard[3] = model.weights[3]
            elif PARAMETERS_TO_ESTIMATE == 'all_global':
                weights_correct_tensorboard = np.ones(7)
                weights_correct_tensorboard[4] = model.weights[0]
                weights_correct_tensorboard[5] = model.weights[1]
                weights_correct_tensorboard[6] = model.weights[2]
        else:
            weights_correct_tensorboard = np.ones(7)

        if epoch % VAL_FREQ == 0:
            writer.add_scalars('Loss', {
                'train': loss_overall / len(train_loader),
                'val': val_loss_overall / len(val_loader),
            }, epoch)
            writer.add_scalars('Location Loss', {
                'train': (1/weights_correct_tensorboard[0])*location_loss_overall / len(train_loader),
                'val': (1/weights_correct_tensorboard[0])*location_val_loss_overall / len(val_loader),
            }, epoch)

            writer.add_scalars('Shape Keys Loss', {
                'train': (1/weights_correct_tensorboard[1])*shape_keys_loss_overall / len(train_loader),
                'val': (1/weights_correct_tensorboard[1])*shape_keys_val_loss_overall / len(val_loader),
            }, epoch)

            writer.add_scalars('Scale Loss', {
                'train': (1/weights_correct_tensorboard[2])*scale_loss_overall / len(train_loader),
                'val': (1/weights_correct_tensorboard[2])*scale_val_loss_overall / len(val_loader),
            }, epoch)

            writer.add_scalars('Rotation Loss', {
                'train': (1/weights_correct_tensorboard[3])*rotation_loss_overall / len(train_loader),
                'val': (1/weights_correct_tensorboard[3])*rotation_val_loss_overall / len(val_loader),
            }, epoch)

            writer.add_scalars('Location Loss Global', {
                'train': (1/weights_correct_tensorboard[4])*location_loss_global_overall / len(train_loader),
                'val': (1/weights_correct_tensorboard[4])*location_val_loss_global_overall / len(val_loader),
            }, epoch)

            writer.add_scalars('Scale Loss Global', {
                'train': (1/weights_correct_tensorboard[5])*scale_loss_global_overall / len(train_loader),
                'val': (1/weights_correct_tensorboard[5])*scale_val_loss_global_overall / len(val_loader),
            }, epoch)

            writer.add_scalars('Rotation Loss Global', {
                'train': (1/weights_correct_tensorboard[6])*rotation_loss_global_overall / len(train_loader),
                'val': (1/weights_correct_tensorboard[6])*rotation_val_loss_global_overall / len(val_loader),
            }, epoch)

        else:
            writer.add_scalars('Loss', {
                'train': loss_overall / len(train_loader),
            }, epoch)
            writer.add_scalars('Location Loss', {
                'train': (1/weights_correct_tensorboard[0])*location_loss_overall / len(train_loader),
            }, epoch)

            writer.add_scalars('Shape Keys Loss', {
                'train': (1/weights_correct_tensorboard[1])*shape_keys_loss_overall / len(train_loader),
            }, epoch)

            writer.add_scalars('Scale Loss', {
                'train': (1/weights_correct_tensorboard[2])*scale_loss_overall / len(train_loader),
            }, epoch)

            writer.add_scalars('Rotation Loss', {
                'train': (1/weights_correct_tensorboard[3])*rotation_loss_overall / len(train_loader),
            }, epoch)

            writer.add_scalars('Location Loss Global', {
                'train': (1/weights_correct_tensorboard[4])*location_loss_global_overall / len(train_loader),
            }, epoch)

            writer.add_scalars('Scale Loss Global', {
                'train': (1/weights_correct_tensorboard[5])*scale_loss_global_overall / len(train_loader),
            }, epoch)

            writer.add_scalars('Rotation Loss Global', {
                'train': (1/weights_correct_tensorboard[6])*rotation_loss_global_overall / len(train_loader),
            }, epoch)

        # learned weights from GradNorm
        if WAY_TO_COMBINE_LOSS == "GradNorm":
            if PARAMETERS_TO_ESTIMATE == 'all':
                writer.add_scalars("weights GradNorm", {
                    "location": model.weights[0],
                    "shape key": model.weights[1],
                    "scale": model.weights[2],
                    "rotation": model.weights[3],
                    "location global": model.weights[4],
                    "scale global": model.weights[5],
                    "rotation global": model.weights[6],
                }, epoch)
            elif PARAMETERS_TO_ESTIMATE == 'all_local':
                writer.add_scalars("weights GradNorm", {
                    "location": model.weights[0],
                    "shape key": model.weights[1],
                    "scale": model.weights[2],
                    "rotation": model.weights[3],
                }, epoch)
            elif PARAMETERS_TO_ESTIMATE == 'all_global':
                writer.add_scalars("weights GradNorm", {
                    "location global": model.weights[0],
                    "scale global": model.weights[1],
                    "rotation global": model.weights[2],
                }, epoch)

        if scheduler is not None:
            scheduler.step()

        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'optimizer_rotation_state_dict': optimizer_rotation.state_dict(),
            'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None,
            'scheduler_rotation_state_dict': scheduler_rotation.state_dict() if scheduler is not None else None,
            'loss': loss_overall / len(train_loader),
            'val_loss': val_loss_overall / len(val_loader) if epoch % VAL_FREQ == 0 else None,
            }, f'{LOGGER_PATH}/model_{epoch}.pth')
        
        epoch += 1

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_data', type=str, required=True, help='Path to training dataset')
    parser.add_argument('--val_data', type=str, required=True, help='Path to validation dataset')
    parser.add_argument('--model_configuration', type=str, default='Swin-XT', required=False, help='Model configuration: Swin-XT (default), Swin-T')
    parser.add_argument('--model_head_configuration', type=str, default='default', required=False, help='Model head configuration: default (default), increased')
    parser.add_argument('--model_window_size', type=int, default=8, required=False, help='Model window size: 8 (default), 4')
    parser.add_argument('--depth', action=argparse.BooleanOptionalAction, help='Whether to use depth images')
    parser.add_argument('--batch_size', type=int, default=24, help='Batch size: 24 (default)')
    parser.add_argument('--epochs', type=int, default=500, help='Number of epochs: 500 (default)')
    parser.add_argument('--parameters_to_estimate', type=str, default='all', help='Parameters to estimate (all, all_local, all_global)')
    parser.add_argument('--num_cam_views', type=int, default=25, required=False, help='Number of camera views per PPM sample: 25 (default), 9, 3, 1)')
    parser.add_argument('--logdir', type=str, required=True, help='Path to log directory')
    parser.add_argument('--val_freq', type=int, default=3, help='Validation frequency: 3 (default)')
    parser.add_argument('--scheduler', default=None, type=str, help='Scheduler: None (default), CosineAnnealingLR')
    parser.add_argument('--learning_rate', type=float, default=1e-3, help='Learning rate: 1e-3 (default)')
    parser.add_argument('--learning_rate_rotation', type=float, default=1e-3, help='Learning rate for rotation parameters: 1e-3 (default)')
    parser.add_argument('--weight_decay', type=float, default=1e-2, help='Weight decay: 1e-2 (default)')
    parser.add_argument('--model_path', type=str, required=False, help='Path to model to continue training')
    parser.add_argument('--way_to_combine_loss', type=str, default="sum", help='Way to combine loss: sum (default), sum_divided_by_max, sum_divided_by_max_geol_squared, sum_divided_by_goal, GradNorm')
    parser.add_argument("--alpha_GradNorm", type=float, default=1.5, help="Asymmetry parameter used in GradNorm: 1.5 (default)")

    # early stopping
    parser.add_argument("--early_stop_method", type=str, default="", help="Method based on which early stopping is evaluated (if not specified, early stopping is not active)")
    parser.add_argument("--early_stop_max_epochs", type=int, default=500, help="Number of epochs: 500 (default)")
    parser.add_argument("--patience", type=int, default=4, help="Number of evaluations with no improvement after which training will be stopped: 4 (default)")
    parser.add_argument("--min_slope", type=float, default=0, help="Minimal slope to quailfiy as improvement: 0 (default)")
    parser.add_argument("--min_delta", type=float, default=-0.01, help="Minimal change in consecutive values to qualify as improvement: -0.01 (default)")

    args = parser.parse_args()

    main(args)
