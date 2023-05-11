# %%
import os.path, sys
sys.path.append(os.path.join(os.path.dirname(os.path.realpath(__file__)), os.pardir))

from src.blender_helpers import Ear
import pandas as pd
import cv2
import matplotlib.pyplot as plt

import matplotlib
matplotlib.use("pgf")
matplotlib.rcParams.update({
    "pgf.texsystem": "pdflatex",
    'font.family': 'serif',
    'text.usetex': True,
    'pgf.rcfonts': False,
    "font.serif" : ["Computer Modern Serif"],
})

# %%
datapath = "D:/git/Mesh2PPM/data/S2_V4_P4/test/img"

result_dir1 = 'D:/owncloud/SONICOM/Events (public)/2023/20230905 Forum Acusticum/Mesh2PPM Pausch Perfler Holighaus Majdak/proceedings_paper/models/ResNet_S2_V4_D2_P4_wd0/test_results'
result_dir2 = 'D:/owncloud/SONICOM/Events (public)/2023/20230905 Forum Acusticum/Mesh2PPM Pausch Perfler Holighaus Majdak/proceedings_paper/models/Swin-XT_S2_V4_D2_P4_wd0/test_results'

model1_dir1 = pd.read_csv(os.path.join(result_dir1,'hausdorff_distances_direction_1.csv').replace("\\","/"), index_col=0)
model1_dir1['path'] = model1_dir1['path'].apply(lambda x: os.path.join(datapath, os.path.basename(x)))

model1_dir2 = pd.read_csv(os.path.join(result_dir1,'hausdorff_distances_direction_2.csv').replace("\\","/"), index_col=0)
model1_dir2['path'] = model1_dir2['path'].apply(lambda x: os.path.join(datapath, os.path.basename(x)))

model2_dir1 = pd.read_csv(os.path.join(result_dir2,'hausdorff_distances_direction_1.csv').replace("\\","/"), index_col=0)
model2_dir1['path'] = model2_dir1['path'].apply(lambda x: os.path.join(datapath, os.path.basename(x)))

model2_dir2 = pd.read_csv(os.path.join(result_dir2,'hausdorff_distances_direction_2.csv').replace("\\","/"), index_col=0)
model2_dir2['path'] = model2_dir2['path'].apply(lambda x: os.path.join(datapath, os.path.basename(x)))


# %%
# get worst ear ids
model1 = model1_dir1 if model1_dir1['hausdorff_max'].max() > model1_dir2['hausdorff_max'].max() else model1_dir2
model2 = model2_dir1 if model2_dir1['hausdorff_max'].max() > model2_dir2['hausdorff_max'].max() else model2_dir2

model1_worst_id = model1['id'][model1['hausdorff_max'].idxmax()]
model1_path = model1['path'][model1['hausdorff_max'].idxmax()]
model2_worst_id = model2['id'][model2['hausdorff_max'].idxmax()]
model2_path = model2['path'][model2['hausdorff_max'].idxmax()]
# %%
# get ground truth
model1_params_gt = pd.read_csv(os.path.join(result_dir1,'ground_truth.csv'), index_col=0)
model1_params_gt = model1_params_gt[model1_params_gt['id'] == model1_worst_id]
model1_params_gt.drop(['id', 'path'], axis=1, inplace=True)
model1_params_gt = model1_params_gt.to_dict('records')[0]

model2_params_gt = pd.read_csv(os.path.join(result_dir2,'ground_truth.csv'), index_col=0)
model2_params_gt = model2_params_gt[model2_params_gt['id'] == model2_worst_id]
model2_params_gt.drop(['id', 'path'], axis=1, inplace=True)
model2_params_gt = model2_params_gt.to_dict('records')[0]

# %%
# get inference prediction
model1_params = pd.read_csv(os.path.join(result_dir1,'inference_results.csv'), index_col=0)
model1_params = model1_params[model1_params['id'] == str('img_'+model1_worst_id)]
model1_params.drop(['id', 'path'], axis=1, inplace=True)
model1_params = model1_params.to_dict('records')[0]

model2_params = pd.read_csv(os.path.join(result_dir2,'inference_results.csv'), index_col=0)
model2_params = model2_params[model2_params['id'] == str('img_'+model2_worst_id)]
model2_params.drop(['id', 'path'], axis=1, inplace=True)
model2_params = model2_params.to_dict('records')[0]

#  %%
# get inference prediction
model1_params_model2 = pd.read_csv(os.path.join(result_dir1,'inference_results.csv'), index_col=0)
model1_params_model2 = model1_params_model2[model1_params_model2['id'] == str('img_'+model2_worst_id)]
model1_params_model2.drop(['id', 'path'], axis=1, inplace=True)
model1_params_model2 = model1_params_model2.to_dict('records')[0]

model2_params_model1 = pd.read_csv(os.path.join(result_dir2,'inference_results.csv'), index_col=0)
model2_params_model1 = model2_params_model1[model2_params_model1['id'] == str('img_'+model1_worst_id)]
model2_params_model1.drop(['id', 'path'], axis=1, inplace=True)
model2_params_model1 = model2_params_model1.to_dict('records')[0]

# %%
ear = Ear()

ear.set_ppm_params(model1_params_gt)
path_to_img, _ = ear.render(arg_res=256) 
img_model1_gt = cv2.imread(path_to_img)

ear.set_ppm_params(model2_params_gt)
path_to_img, _ = ear.render(arg_res=256)
img_model2_gt = cv2.imread(path_to_img)

ear.set_ppm_params(model1_params)
path_to_img, _ = ear.render(arg_res=256)
img_model1 = cv2.imread(path_to_img)

ear.set_ppm_params(model2_params)
path_to_img, _ = ear.render(arg_res=256)
img_model2 = cv2.imread(path_to_img)

ear.set_ppm_params(model1_params_model2)
path_to_img, _ = ear.render(arg_res=256)
img_model1_model2 = cv2.imread(path_to_img)

ear.set_ppm_params(model2_params_model1)
path_to_img, _ = ear.render(arg_res=256)
img_model2_model1 = cv2.imread(path_to_img)


# %%
fig, axs = plt.subplots(3, 2, figsize=(4, 6))
axs[0,0].imshow(img_model1_gt)
# axs[0, 0].set_title('Model 1 GT')
axs[0,0].set_title('CNN-Reg')
axs[0,0].set_ylabel('Target\n(worst PPM)')
axs[0,0].set_yticklabels([])
axs[0,0].set_xticklabels([])
axs[0,0].set_yticks([])
axs[0,0].set_xticks([])
axs[0,0].set_aspect('equal')

axs[0,1].imshow(img_model2_gt)
# axs[0, 1].set_title('Model 2 GT')
axs[0,1].set_title('Swin-XT')
axs[0,1].axis('off')
axs[0,1].set_aspect('equal')

axs[1,0].imshow(img_model1)
# axs[1, 0].set_title('Model 1')
axs[1,0].set_ylabel('Worst PPM\nCNN-Reg')
axs[1,0].set_yticklabels([])
axs[1,0].set_xticklabels([])
axs[1,0].set_yticks([])
axs[1,0].set_xticks([])
axs[1,0].set_aspect('equal')

axs[1,1].imshow(img_model2)
# axs[1, 1].set_title('Model 2')
axs[1,1].axis('off')
axs[1,1].set_aspect('equal')

axs[2,0].imshow(img_model1_model2)
# axs[2, 0].set_title('Model 1 with Model 2 params')
axs[2,0].set_ylabel('Worst PPM\nSwin-XT')
axs[2,0].set_yticklabels([])
axs[2,0].set_xticklabels([])
axs[2,0].set_yticks([])
axs[2,0].set_xticks([])
axs[2,0].set_aspect('equal')

axs[2,1].imshow(img_model2_model1)
# axs[2, 1].set_title('Model 2 with Model 1 params')
axs[2,1].axis('off')
axs[2,1].set_aspect('equal')

plt.subplots_adjust(wspace=None, hspace=None)




# %%

plt.savefig("D:/owncloud/SONICOM/Events (public)/2023/20230905 Forum Acusticum/Mesh2PPM Pausch Perfler Holighaus Majdak/proceedings_paper/figures/images/img_comparison.eps", 
                format="eps",bbox_inches='tight')