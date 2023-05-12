import os.path, sys
sys.path.append(os.path.join(os.path.dirname(os.path.realpath(__file__)), os.pardir))

from src.blender_helpers import Ear
import pandas as pd
import cv2
import matplotlib.pyplot as plt

datapath = "D:/git/Mesh2PPM/data/S2_V4_P4/test/img"

result_dir1 = 'D:/owncloud/SONICOM/Events (public)/2023/20230905 Forum Acusticum/Mesh2PPM Pausch Perfler Holighaus Majdak/proceedings_paper/models/ResNet_S2_V4_D2_P4_wd0/test_results'

model1_dir1 = pd.read_csv(os.path.join(result_dir1,'inference_results_train.csv').replace("\\","/"), index_col=0)
model1_dir1['path'] = model1_dir1['path'].apply(lambda x: os.path.join(datapath, os.path.basename(x)))

model1_dir1.drop(['id', 'path'], axis=1, inplace=True)
model1_dir1 = model1_dir1.to_dict('records')

# select random ears
import random
# random.seed(42)
random_sel = random.sample(model1_dir1, 9)

# plot random ears

img_all = []
for params in random_sel:
    ear = Ear()
    ear.set_ppm_params(params)
    img_path, _ = ear.render(256)
    img = cv2.imread(img_path)
    img_all.append(img)

# plot all ears in subplots
fig, axs = plt.subplots(3, 3, figsize=(6,6))
for i, ax in enumerate(axs.flat):
    ax.imshow(img_all[i])
    ax.axis('off')

plt.show()



