#----------------------------------------------------------------------------------------------------
# code for GradNorm is taken from following GitHub repo: https://github.com/brianlan/pytorch-grad-norm
#-----------------------------------------------------------------------------------------------------
import random
import argparse
import torch
import numpy as np
import yaml
from torch.utils.tensorboard import SummaryWriter

from src.dataset import Mesh2PPMDataset
from src.losses import LocationLoss, GeodesicLoss6D, ShapeKeysLoss, ScaleLoss
from src.swin_transformer_v2 import SwinTransformerV2

# set seed
torch.manual_seed(0)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
random.seed(0)
np.random.seed(0)

def main(args):
    # MARK: - Parameters
    print(f"Configuration used: {args.configuration}")
    with open(args.configuration, 'r') as file:
        CONFIGURATION = yaml.safe_load(file)
    print(DEVICE := 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')

    # MARK: - Dataset
    train_dataset = Mesh2PPMDataset(
        dataset_dir=CONFIGURATION['dataset']['root_train'],
        depth=CONFIGURATION['model']['depth'],
        num_cam_views=CONFIGURATION['model']['number_of_camera_views'])

    val_dataset = Mesh2PPMDataset(
        dataset_dir=CONFIGURATION['dataset']['root_val'],
        depth=CONFIGURATION['model']['depth'],
        num_cam_views=CONFIGURATION['model']['number_of_camera_views'])

    # MARK: - Data loader
    # set the seed for the data loader
    g = torch.Generator()
    g.manual_seed(0)

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=CONFIGURATION['dataset']['train_batch_size'],
        num_workers=CONFIGURATION['dataset']['num_workers'],
        generator=g,
        shuffle=True,
        )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=CONFIGURATION['dataset']['val_batch_size'],
        num_workers=CONFIGURATION['dataset']['num_workers'],
        shuffle=False,
        )

    # MARK: - Model
    model = SwinTransformerV2(
        img_size=CONFIGURATION['model']['img_size'],
        in_chans=2*CONFIGURATION['model']['number_of_camera_views'] if CONFIGURATION['model']['depth'] else CONFIGURATION['model']['number_of_camera_views'],
        num_classes=188,
        window_size=CONFIGURATION['model']['window_size'],
        depths=CONFIGURATION['model']['depths'],
        num_heads=CONFIGURATION['model']['num_heads'],
        weights=torch.ones(4),
    ).to(DEVICE)

    # MARK: - Loss function
    location_loss = LocationLoss()
    rotation_loss = GeodesicLoss6D()
    shape_keys_loss = ShapeKeysLoss()
    scale_loss = ScaleLoss()

    # MARK: - Optimizer
    optimizer = torch.optim.AdamW(model.parameters(),
                                lr=CONFIGURATION['optim']['learning_rate'],
                                weight_decay=CONFIGURATION['optim']['weight_decay'])

    # MARK: - Scheduler
    if CONFIGURATION['scheduler']['name'].lower() == 'cosineannealinglr':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIGURATION['training']['epochs'])
    else:
        scheduler = None

    # MARK: - Tensorboard
    writer = SummaryWriter(CONFIGURATION['stats']['logdir'])

    # MARK: - Training
    epoch = 0
    while epoch < CONFIGURATION['training']['epochs']:
        print(f'Epoch: {epoch}')
        model.train()

        location_loss_overall = 0
        shape_keys_loss_overall = 0
        scale_loss_overall = 0
        rotation_loss_overall = 0
        loss_overall = 0
        loss_overall_unweighted = 0

        location_val_loss_overall = 0
        shape_keys_val_loss_overall = 0
        scale_val_loss_overall = 0
        rotation_val_loss_overall = 0
        val_loss_overall = 0
        val_loss_overall_unweighted = 0

        for batch_idx, batch in enumerate(train_loader):
            model_input, ppm_parameters, point_clouds, file_identifiers = batch

            location_target = ppm_parameters['location'].squeeze().to(DEVICE)
            rotation_target = ppm_parameters['rotation'].squeeze().to(DEVICE)
            shape_target = ppm_parameters['shape'].squeeze().to(DEVICE)
            scale_target = ppm_parameters['scale'].squeeze().to(DEVICE)
            model_input = model_input.to(DEVICE)

            prediction = model(model_input)

            location_loss_i = location_loss(location_target, prediction[:,:location_target.shape[-1]])
            location_loss_overall += location_loss_i.item()
            scale_loss_i = scale_loss(scale_target, prediction[:, location_target.shape[-1]:location_target.shape[-1]+scale_target.shape[-1]])
            scale_loss_overall += scale_loss_i.item()
            shape_keys_loss_i = shape_keys_loss(shape_target, prediction[:, location_target.shape[-1]+scale_target.shape[-1]:location_target.shape[-1]+scale_target.shape[-1]+shape_target.shape[-1]])
            shape_keys_loss_overall += shape_keys_loss_i.item()
            rotation_loss_i = rotation_loss(rotation_target, prediction[:, location_target.shape[-1]+scale_target.shape[-1]+shape_target.shape[-1]:])
            rotation_loss_overall += rotation_loss_i.item()

            task_loss = torch.stack([location_loss_i, scale_loss_i, shape_keys_loss_i, rotation_loss_i])
            loss_overall_unweighted += torch.sum(task_loss).item()

            weighted_task_loss = torch.mul(model.weights, task_loss)

            if batch_idx == 0:
                initial_task_loss = task_loss.data.cpu().numpy()

            loss = torch.sum(weighted_task_loss)
            loss_overall += loss.item()
            optimizer.zero_grad()
            loss.backward(retain_graph=True)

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
            constant_term = torch.tensor(mean_norm * (inverse_train_rate ** CONFIGURATION['grad_norm']['alpha']), requires_grad=False)
            constant_term = constant_term.to(DEVICE)
            grad_norm_loss = torch.sum(torch.abs(norms - constant_term))

            # compute the gradient for the weights
            model.weights.grad = torch.autograd.grad(grad_norm_loss, model.weights)[0]

            optimizer.step()

            # if batch_idx == 0:
            #     ppm_img, ppm_target_img = get_first_ppm_render_from_batch(
            #         location_parameters=train_dataset.location_parameters,
            #         rotation_parameters=train_dataset.rotation_parameters,
            #         scale_parameters=train_dataset.scale_parameters,
            #         shape_parameters=train_dataset.shape_parameters,
            #         location_target=location_target[0].detach().cpu(),
            #         rotation_target=rotation_target[0].detach().cpu(),
            #         scale_target=scale_target[0].detach().cpu(),
            #         shape_target=shape_target[0].detach().cpu(),
            #         location_prediction=prediction[:,:location_target.shape[-1]][0].detach().cpu(),
            #         rotation_prediction=prediction[:, location_target.shape[-1]+scale_target.shape[-1]+shape_target.shape[-1]:][0].detach().cpu(),
            #         scale_prediction=prediction[:, location_target.shape[-1]:location_target.shape[-1]+scale_target.shape[-1]][0].detach().cpu(),
            #         shape_prediction=prediction[:, location_target.shape[-1]+scale_target.shape[-1]:location_target.shape[-1]+scale_target.shape[-1]+shape_target.shape[-1]][0].detach().cpu(),
            #     )

            #     writer.add_image('Train/PPM', ppm_img, epoch, dataformats='HW')
            #     writer.add_image('Train/PPM_target', ppm_target_img, epoch, dataformats='HW')


        normalize_coeff = len(task_loss) / torch.sum(model.weights.data, dim = 0)
        model.weights.data = model.weights.data * normalize_coeff

        if shape_keys_loss == 0 and epoch == CONFIGURATION['training']['epochs'] - 1:
            model.eval()
            with torch.no_grad():
                for batch_idx, batch in enumerate(train_loader):
                    model_input, ppm_parameters, point_clouds, file_identifiers = batch

                    location_target = ppm_parameters['location'].squeeze().to(DEVICE)
                    rotation_target = ppm_parameters['rotation'].squeeze().to(DEVICE)
                    shape_target = ppm_parameters['shape'].squeeze().to(DEVICE)
                    scale_target = ppm_parameters['scale'].squeeze().to(DEVICE)
                    model_input = model_input.to(DEVICE)

                    prediction = model(model_input)

                    location_loss_i = location_loss(location_target, prediction[:,:location_target.shape[-1]])
                    location_val_loss_overall += location_loss_i.item()
                    scale_loss_i = scale_loss(scale_target, prediction[:, location_target.shape[-1]:location_target.shape[-1]+scale_target.shape[-1]])
                    scale_val_loss_overall += scale_loss_i.item()
                    shape_keys_loss_i = shape_keys_loss(shape_target, prediction[:, location_target.shape[-1]+scale_target.shape[-1]:location_target.shape[-1]+scale_target.shape[-1]+shape_target.shape[-1]])
                    shape_keys_val_loss_overall += shape_keys_loss_i.item()
                    rotation_loss_i = rotation_loss(rotation_target, prediction[:, location_target.shape[-1]+scale_target.shape[-1]+shape_target.shape[-1]:])
                    rotation_val_loss_overall += rotation_loss_i.item()

                    task_loss = torch.stack([location_loss_i, scale_loss_i, shape_keys_loss_i, rotation_loss_i])
                    val_loss_overall_unweighted += torch.sum(task_loss).item()
                    weighted_task_loss = torch.mul(model.weights, task_loss)
                    val_loss = torch.sum(weighted_task_loss)
                    val_loss_overall += val_loss.item()

                    # if batch_idx == 0:
                    #     ppm_img, ppm_target_img = get_first_ppm_render_from_batch(
                    #         location_parameters=train_dataset.location_parameters,
                    #         rotation_parameters=train_dataset.rotation_parameters,
                    #         scale_parameters=train_dataset.scale_parameters,
                    #         shape_parameters=train_dataset.shape_parameters,
                    #         location_target=location_target[0].detach().cpu(),
                    #         rotation_target=rotation_target[0].detach().cpu(),
                    #         scale_target=scale_target[0].detach().cpu(),
                    #         shape_target=shape_target[0].detach().cpu(),
                    #         location_prediction=prediction[:,:location_target.shape[-1]][0].detach().cpu(),
                    #         rotation_prediction=prediction[:, location_target.shape[-1]+scale_target.shape[-1]+shape_target.shape[-1]:][0].detach().cpu(),
                    #         scale_prediction=prediction[:, location_target.shape[-1]:location_target.shape[-1]+scale_target.shape[-1]][0].detach().cpu(),
                    #         shape_prediction=prediction[:, location_target.shape[-1]+scale_target.shape[-1]:location_target.shape[-1]+scale_target.shape[-1]+shape_target.shape[-1]][0].detach().cpu(),
                    #     )

                    #     writer.add_image('Val/PPM', ppm_img, epoch, dataformats='HW')
                    #     writer.add_image('Val/PPM_target', ppm_target_img, epoch, dataformats='HW')

            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None,
                'loss': loss_overall / len(train_loader),
                'val_loss': val_loss_overall / len(val_loader) if epoch % CONFIGURATION['stats']['val_freq'] == 0 and epoch == CONFIGURATION['training']['epochs'] - 1 else None,
                'loss_unweighted': loss_overall_unweighted / len(train_loader),
                'val_loss_unweighted': val_loss_overall_unweighted / len(val_loader) if epoch % CONFIGURATION['stats']['val_freq'] == 0 and epoch == CONFIGURATION['training']['epochs'] - 1 else None,
                }, f"{CONFIGURATION['stats']['logdir']}/model_{epoch}.pth")

        if scheduler is not None:
            scheduler.step()

        print(f'\tLoss: {loss_overall / len(train_loader)}' + \
            (f'\n\tVal Loss: {val_loss_overall / len(val_loader)}' if epoch % CONFIGURATION['stats']['val_freq'] == 0 and epoch == CONFIGURATION['training']['epochs'] - 1 else ''))

        weights_correct_tensorboard = model.weights

        if epoch % CONFIGURATION['stats']['val_freq'] == 0 and epoch == CONFIGURATION['training']['epochs'] - 1:
            writer.add_scalars('Loss', {
                'train': loss_overall / len(train_loader),
                'val': val_loss_overall / len(val_loader),
            }, epoch)

            writer.add_scalars('Unweighted Loss', {
                'train': loss_overall_unweighted / len(train_loader),
                'val': val_loss_overall_unweighted / len(val_loader),
            }, epoch)

            writer.add_scalars('Location Loss', {
                'train': location_loss_overall / len(train_loader),
                'val': location_val_loss_overall / len(val_loader),
            }, epoch)

            writer.add_scalars('Scale Loss', {
                'train': scale_loss_overall / len(train_loader),
                'val': scale_val_loss_overall / len(val_loader),
            }, epoch)

            writer.add_scalars('Shape Keys Loss', {
                'train': shape_keys_loss_overall / len(train_loader),
                'val': shape_keys_val_loss_overall / len(val_loader),
            }, epoch)

            writer.add_scalars('Rotation Loss', {
                'train': rotation_loss_overall / len(train_loader),
                'val': rotation_val_loss_overall / len(val_loader),
            }, epoch)


        else:
            writer.add_scalars('Loss', {
                'train': loss_overall / len(train_loader),
            }, epoch)

            writer.add_scalars('Unweighted Loss', {
                'train': loss_overall_unweighted / len(train_loader),
            }, epoch)


            writer.add_scalars('Location Loss', {
                'train': location_loss_overall / len(train_loader),
            }, epoch)

            writer.add_scalars('Scale Loss', {
                'train': scale_loss_overall / len(train_loader),
            }, epoch)

            writer.add_scalars('Shape Keys Loss', {
                'train': shape_keys_loss_overall / len(train_loader),
            }, epoch)

            writer.add_scalars('Rotation Loss', {
                'train': rotation_loss_overall / len(train_loader),
            }, epoch)

        # learned weights from GradNorm
        writer.add_scalars("Weights GradNorm", {
            "location": model.weights[0],
            "scale": model.weights[1],
            "shape key": model.weights[2],
            "rotation": model.weights[3],
        }, epoch)

        epoch += 1

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--configuration', required=True, help='Path to configuration file.')
    args = parser.parse_args()
    main(args)
