# %%
from src.math_helpers import hausdorff_dist

import os
import numpy as np
import pandas as pd
from tqdm import tqdm

# %%
pt_folder = 'dataset1000/train/pt_clouds'

point_clouds = []

for file in tqdm(os.listdir(pt_folder)):
    if file.endswith('.npy') and 'point_cloud' in file:
        point_clouds.append(np.load(os.path.join(pt_folder, file)))

# %%
# calc hausdorff distance for all point clouds
hausdorffs = []

for i in tqdm(range(len(point_clouds))):
    hausdorff_i = []
    for j in range(len(point_clouds)):
        if i != j:
            hausdorff_i.append(hausdorff_dist(point_clouds[i], point_clouds[j],'gen'))
    # print(np.mean(hausdorff_i))
    hausdorffs.append(np.mean(hausdorff_i))

# %%
# save hausdorff distance
hausdorffs = np.array(hausdorffs)
np.save('hausdorffs.npy', hausdorffs)
# %%
import matplotlib.pyplot as plt
import numpy as np

hausdorffs = np.load('hausdorffs.npy')
plt.hist(hausdorffs, bins=20)
print('Mean: ', np.mean(hausdorffs))
print('Std: ', np.std(hausdorffs))
print('Max: ', np.max(hausdorffs))
print('Min: ',np.min(hausdorffs))
plt.show()
# %%
