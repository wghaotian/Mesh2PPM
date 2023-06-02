# %%
import os.path, sys
import tempfile
from ppm import PPM
import pandas as pd
import cv2
import matplotlib.pyplot as plt

# %%
datapath = '/Users/felixperfler/Documents/ISF/Mesh2PPM/dataset100c/test/img'
result_dir = '/Users/felixperfler/Documents/ISF/Mesh2PPM/logs'

model_dir1 = pd.read_csv(os.path.join(result_dir,'hausdorff_distances_direction_1.csv').replace("\\","/"), index_col=0)
model_dir2 = pd.read_csv(os.path.join(result_dir,'hausdorff_distances_direction_2.csv').replace("\\","/"), index_col=0)

# %%
# get worst ear ids
model = model_dir1 if model_dir1['hausdorff_max'].max() > model_dir2['hausdorff_max'].max() else model_dir2

model_worst_id = model['id'][model['hausdorff_max'].idxmax()]
model_worst_path = model['path'][model['hausdorff_max'].idxmax()]

model_mean_id = model['id'][model['hausdorff_mean'].idxmax()]
model_mean_path = model['path'][model['hausdorff_mean'].idxmax()]

# %%
# get ground truth
model_worst_params_gt = pd.read_csv(os.path.join(result_dir,'ground_truth.csv'), index_col=0)
model_worst_params_gt = model_worst_params_gt[model_worst_params_gt['id'] == model_worst_id]
model_worst_params_gt.drop(['id', 'path'], axis=1, inplace=True)
model_worst_params_gt = model_worst_params_gt.to_dict('records')[0]

model_mean_params_gt = pd.read_csv(os.path.join(result_dir,'ground_truth.csv'), index_col=0)
model_mean_params_gt = model_mean_params_gt[model_mean_params_gt['id'] == model_mean_id]
model_mean_params_gt.drop(['id', 'path'], axis=1, inplace=True)
model_mean_params_gt = model_mean_params_gt.to_dict('records')[0]

# %%
# get inference prediction
model_worst_params = pd.read_csv(os.path.join(result_dir,'inference_results.csv'), index_col=0)
model_worst_params = model_worst_params[model_worst_params['id'] == str(model_worst_id)]
model_worst_params.drop(['id', 'path'], axis=1, inplace=True)
model_worst_params = model_worst_params.to_dict('records')[0]

model_mean_params = pd.read_csv(os.path.join(result_dir,'inference_results.csv'), index_col=0)
model_mean_params = model_mean_params[model_mean_params['id'] == str(model_mean_id)]
model_mean_params.drop(['id', 'path'], axis=1, inplace=True)
model_mean_params = model_mean_params.to_dict('records')[0]

# %%
tempdir = tempfile.TemporaryDirectory().name
ear = PPM(from_dict=model_worst_params_gt)
ear.render(resolution=256, filepath=tempdir, filename='img', depth=False)
img_model_worst_gt = cv2.imread(tempdir+'/img.png')

tempdir = tempfile.TemporaryDirectory().name
ear = PPM(from_dict=model_worst_params)
ear.render(resolution=256, filepath=tempdir, filename='img', depth=False)
img_model_worst_params =cv2.imread(tempdir+'/img.png')

tempdir = tempfile.TemporaryDirectory().name
ear = PPM(from_dict=model_mean_params_gt)
ear.render(resolution=256, filepath=tempdir, filename='img', depth=False)
img_model_mean_gt = cv2.imread(tempdir+'/img.png')

tempdir = tempfile.TemporaryDirectory().name
ear = PPM(from_dict=model_mean_params)
ear.render(resolution=256, filepath=tempdir, filename='img', depth=False)
img_model_mean = cv2.imread(tempdir+'/img.png')

# %%
fig, axs = plt.subplots(2, 2)

axs[0,0].imshow(img_model_worst_gt)
axs[0,1].imshow(img_model_worst_params)
axs[1,0].imshow(img_model_mean_gt)
axs[1,1].imshow(img_model_mean)

axs[0,0].axis('off')
axs[0,1].axis('off')
axs[1,0].axis('off')
axs[1,1].axis('off')

axs[0,0].set_title('Ground Truth')
axs[0,1].set_title('Inference')
axs[0,0].set_ylabel('Worst Ear',multialignment='center')
axs[1,0].set_ylabel('Mean Ear',multialignment='center')

plt.show()
