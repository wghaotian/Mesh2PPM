# %%
import pandas as pd
import seaborn as sns

# %%
model1_dir1 = pd.read_csv('/Users/felixperfler/Documents/ISF/Mesh2PPM/model_evaluation/test/hausdorff_distances_direction_1.csv', index_col=0)
model1_dir2 = pd.read_csv('/Users/felixperfler/Documents/ISF/Mesh2PPM/model_evaluation/test/hausdorff_distances_direction_2.csv', index_col=0)

model2_dir1 = pd.read_csv('/Users/felixperfler/Documents/ISF/Mesh2PPM/model_evaluation/test copy/hausdorff_distances_direction_1.csv', index_col=0)
model2_dir2 = pd.read_csv('/Users/felixperfler/Documents/ISF/Mesh2PPM/model_evaluation/test copy/hausdorff_distances_direction_2.csv', index_col=0)

# %%
# calculate generalised hausdorff distance
model1 = model1_dir1 if model1_dir1['hausdorff_max'].max() > model1_dir2['hausdorff_max'].max() else model1_dir2
model2 = model2_dir1 if model2_dir1['hausdorff_max'].max() > model2_dir2['hausdorff_max'].max() else model2_dir2
# %%
model1['model'] = 'model1'
model2['model'] = 'model2'

model = pd.concat([model1, model2])

# %%
sns.boxplot(x="model", y="hausdorff_max",
            hue="model", 
            data=model)
# %%
