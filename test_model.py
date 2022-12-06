# %%
import torch
import torch.nn.functional as F
import numpy as np
import os
import matplotlib.pyplot as plt
from tqdm import tqdm

from src.helper import check_available_device
from src.dataset import SonicomData
from src.model import sonicom_cnn3_zhou2021
from src.matlab_interface import MatlabInterface

mat_install = '/Applications/MATLAB_R2022b.app/bin/matlab'

model_dir = '/Users/felixperfler/Documents/ISF/Mesh2PPM/models_all_params/model_multi_view/model_weights'

overall_dataset_dir = '/Users/felixperfler/ownCloud/SONICOM/WP1/Mesh2PPM/Experiments/pytorch_cnn_sonicom/python/data/sonicom'
label_list = []
viewmode = 'multi_view_tensor'
ear = 'L'
setname = 'test'
datatype = 'img'
scenario = 'pinna'
img_size = 256

device = check_available_device()

max_epoch = len(os.listdir(model_dir))

loss = np.zeros(max_epoch)
val_loss = np.zeros(max_epoch)

training_mae = np.zeros(max_epoch)
val_mae = np.zeros(max_epoch)

best_val_loss_epoch = 0
best_val_loss = np.inf
running_val_loss = []

for file in os.listdir(model_dir):
    if file.endswith('.pt'):
        checkpoint = torch.load(os.path.join(model_dir, file), map_location=device)
        checkpoint_epoch = checkpoint['epoch']-1
        loss[checkpoint_epoch] = checkpoint['loss']
        val_loss[checkpoint_epoch] = checkpoint['val_loss']

        # training_mae[checkpoint_epoch] = checkpoint['test_mae']
        # val_mae[checkpoint_epoch] = checkpoint['val_mae']

        running_val_loss.append(checkpoint['val_loss'])

        # if val_loss[checkpoint_epoch] < val_loss and val_loss[checkpoint_epoch][best_val_loss_epoch] > 2*np.std(running_val_loss):
        if val_loss[checkpoint_epoch] < best_val_loss:
            best_val_loss_epoch = checkpoint_epoch

print('Best val loss: ', val_loss[best_val_loss_epoch], ' at epoch: ', best_val_loss_epoch+1)

# %%
# load test data
semicom_test_data = SonicomData(
                img_size=img_size,
                overall_dataset_dir=overall_dataset_dir,
                viewmode=viewmode, ear=ear,
                setname=setname,
                datatype=datatype,
                scenario=scenario,
                label_list=label_list)

test_dataset = torch.utils.data.DataLoader(semicom_test_data, batch_size=1, shuffle=False)

# load best model
best_model = torch.load(os.path.join(model_dir, f'model_epoch_{best_val_loss_epoch+1}.pt'), map_location=device)

params ={
    'num_chan': 32,
    'num_ppm_params': len(semicom_test_data.all_labels_meanings),
    'label_list': len(semicom_test_data.all_labels_meanings),
    'num_in_chan': semicom_test_data.num_in_chan,
}

model = sonicom_cnn3_zhou2021(params).to(device)
model.load_state_dict(best_model['model_state_dict'])

# %% 
# test model
running_loss = np.zeros(len(test_dataset))
test_mse = np.zeros((len(test_dataset), len(semicom_test_data.label_meanings)))
test_rmse = np.zeros((len(test_dataset), len(semicom_test_data.label_meanings)))
test_mae = np.zeros((len(test_dataset), len(semicom_test_data.label_meanings)))
test_ears = np.zeros((len(test_dataset), 25, 256, 256))
test_ppm = np.zeros((len(test_dataset), len(semicom_test_data.label_meanings)))
test_target_ppm = np.zeros((len(test_dataset), len(semicom_test_data.label_meanings)))

loss_fn = F.mse_loss
for i, batch in enumerate(tqdm(test_dataset)):
    img = batch['img'].to(device)
    label = batch['label'].to(device)

    pred = model(img)

    running_loss[i] = loss_fn(pred, label).item()
    test_ears[i] = img[0].cpu().detach().numpy()
    test_ppm[i] = pred.cpu().detach().numpy()
    test_target_ppm[i] = label.cpu().detach().numpy()

    for paran_j in range(len(semicom_test_data.label_meanings)):
        test_mse[i, paran_j] = F.mse_loss(pred[:, paran_j], label[:, paran_j]).item()
        test_rmse[i, paran_j] = np.sqrt(test_mse[i, paran_j])
        test_mae[i, paran_j] = F.l1_loss(pred[:, paran_j], label[:, paran_j]).item()

print('Test loss: ', np.mean(running_loss))
print('Test RMSE: ', np.mean(test_rmse))
print('Test MAE: ', np.mean(test_mae))

# %%
mat = MatlabInterface(mat_install)


# get the ear with the highest error
max_error = np.max(running_loss)
max_error_idx = np.argmax(running_loss)
max_error_ear = test_ears[max_error_idx]
max_error_ppm = test_ppm[max_error_idx]
max_error_ppm_ear = mat.create_img_from_ppm(max_error_ppm)

min_error = np.min(running_loss)
min_error_idx = np.argmin(running_loss)
min_error_ear = test_ears[min_error_idx]
min_error_ppm = test_ppm[min_error_idx]
min_error_ppm_ear = mat.create_img_from_ppm(min_error_ppm)

mean_error = np.mean(running_loss)
mean_error_idx = np.argmin(np.abs(running_loss - mean_error))
mean_error_ear = test_ears[mean_error_idx]
mean_error_ppm = test_ppm[mean_error_idx]
max_error_ppm_ear = mat.create_img_from_ppm(mean_error_ppm)

# %%
# plot ear and ppm_ear side by side
fig, ax = plt.subplots(1, 2, figsize=(15, 5))
ax[0].imshow(max_error_ear[12], cmap='gray')
ax[1].imshow(max_error_ppm_ear, cmap='gray')
fig.suptitle('Ear with highest error')

fig, ax = plt.subplots(1, 2, figsize=(15, 5))
ax[0].imshow(min_error_ear[12], cmap='gray')
ax[1].imshow(min_error_ppm_ear, cmap='gray')
fig.suptitle('Ear with lowest error')

fig, ax = plt.subplots(1, 2, figsize=(15, 5))
ax[0].imshow(mean_error_ear[12], cmap='gray')
ax[1].imshow(mean_error_ppm_ear, cmap='gray')
fig.suptitle('Ear with mean error')

# %%
