# %%
import pandas as pd
import seaborn as sns
import tikzplotlib
sns.set(rc={'text.usetex' : True})
sns.set_style("whitegrid")
sns.set_palette("gist_gray_r")

import matplotlib.pyplot as plt

# %%
model1_dir1 = pd.read_csv('D:/owncloud/SONICOM/Events (public)/2023/20230905 Forum Acusticum/Mesh2PPM Pausch Perfler Holighaus Majdak/proceedings_paper/models/ResNet_S2_V4_D2_P4_wd0/test_results/hausdorff_distances_direction_1.csv', index_col=0)
model1_dir2 = pd.read_csv('D:/owncloud/SONICOM/Events (public)/2023/20230905 Forum Acusticum/Mesh2PPM Pausch Perfler Holighaus Majdak/proceedings_paper/models/ResNet_S2_V4_D2_P4_wd0/test_results/hausdorff_distances_direction_2.csv', index_col=0)

model2_dir1 = pd.read_csv('D:/owncloud/SONICOM/Events (public)/2023/20230905 Forum Acusticum/Mesh2PPM Pausch Perfler Holighaus Majdak/proceedings_paper/models/Swin-XT_S2_V4_D2_P4_wd0/test_results/hausdorff_distances_direction_1.csv', index_col=0)
model2_dir2 = pd.read_csv('D:/owncloud/SONICOM/Events (public)/2023/20230905 Forum Acusticum/Mesh2PPM Pausch Perfler Holighaus Majdak/proceedings_paper/models/Swin-XT_S2_V4_D2_P4_wd0/test_results/hausdorff_distances_direction_2.csv', index_col=0)

# %%
# calculate generalised hausdorff distance
model1_dir_max = model1_dir1 if model1_dir1['hausdorff_max'].max() > model1_dir2['hausdorff_max'].max() else model1_dir2
model2_dir_max = model2_dir1 if model2_dir1['hausdorff_max'].max() > model2_dir2['hausdorff_max'].max() else model2_dir2
# %%

model1_long = pd.melt(model1_dir_max, id_vars=["id","path"], var_name="Metric", value_name="Error (mm)")
model1_long['Architecture'] = 'CNN-Reg'

model2_long = pd.melt(model2_dir_max, id_vars=["id","path"], 
                      var_name="Metric", 
                      value_name="Error (mm)")
model2_long['Architecture'] = 'Swin-XT'

models = pd.concat([model1_long, model2_long])
models = models[models.Metric != 'hausdorff_min']
models = models.replace({'hausdorff_max': '$d_\mathrm{H}$',
                         'hausdorff_mean': '\emph{M}$(d(\cdot))$', 
                         'hausdorff_median': '\emph{Mdn}$(d(\cdot))$'})

# switching to R because seaborn plots are buggy...
result_dir = 'D:/owncloud/SONICOM/Events (public)/2023/20230905 Forum Acusticum/Mesh2PPM Pausch Perfler Holighaus Majdak/proceedings_paper/figures/pointwise_distance_test/'
models.to_csv(f'{result_dir}/pointwise_distance_test.csv')

# %%
sns.boxplot(x="Architecture", y="Error (mm)",
            hue="Metric",
            width=0.9,
            data=models)

# %%
