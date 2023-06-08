# %%
import pandas as pd
import seaborn as sns

import matplotlib.pyplot as plt

# %%
model_dir_path = '/Users/felixperfler/Documents/ISF/Mesh2PPM/logs'

model_dir1 = pd.read_csv(f'{model_dir_path}/hausdorff_distances_direction_1.csv', index_col=0)
model_dir2 = pd.read_csv(f'{model_dir_path}/hausdorff_distances_direction_2.csv', index_col=0)


model1 = model_dir1 if model_dir1['hausdorff_max'].mean() > model_dir2['hausdorff_max'].mean() else model_dir2
model1['Distances'] = 'Distances'
# %%

model_melt = pd.melt(model1, id_vars=['Distances'], value_vars=['hausdorff_max', 'hausdorff_mean', 'hausdorff_median'], var_name='metric', value_name='value')
model_melt = model_melt.replace({
    'hausdorff_max': 'Haussdorff',
    'hausdorff_mean': 'Mean Distance',
    'hausdorff_median': 'Median Distance'})

sns.set_theme(style="ticks", palette="dark")
sns.set_context("paper", font_scale=1.5)
sns.set_style("whitegrid")

fig = plt.figure()
ax = sns.boxplot(
        x="Distances",
        y="value",
        hue="metric",
        data=model_melt,
        width=.5,
    )

ax.set(ylabel='Error [mm]')
ax.set(xlabel='')
leg=ax.legend(title='Metric', frameon=False, alignment='left')
plt.show()
