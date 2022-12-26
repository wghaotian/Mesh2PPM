# Mesh2PPM
Code aiming at estimating PPM parameters from geometry (meshes, clouds, images)

## Installation
### Dependencies
- PyTorch (https://pytorch.org/get-started/locally/)
- Toml
- Matplotlib
- tqdm
- CV2 (opencv-python, use pip)
- bpy (use pip)
- pyntcloud (use pip)
- Scipy
- pyquaternion (use pip)
- tensorboardX (use pip)

tested with python 3.10

### On Clip
Use interactive GPU-node and create new conda environment. Install all dependencies.

## Usage
### Local
call `python main.py` with the folder containing the config.toml file. This directory will be used for saving the model weights and tensorboard logs.

### On Clip
Use *.sbatch file. For reference:

- train single model:

```
#!/bin/bash

#SBATCH -p g                    # to get on part g
#SBATCH --gres=gpu:1  
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem-per-cpu=4G
#SBATCH --time=30:00
#SBATCH --qos=short
#SBATCH --output=train.out

cd Mesh2PPM
/users/felix.perfler/.conda/envs/Mesh2PPM_env/bin/python main.py /users/felix.perfler/models_all_params/model_multi_view
```

- train multiple models:

```
#!/bin/bash

# === SLURM directives ===

#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4G

#SBATCH --time=30:00
#SBATCH --qos=short
#SBATCH -p g                    # to get on part g
#SBATCH --gres=gpu:1  

#SBATCH --array=1-2

# Abbreviations in file names:
# %A -> SLURM_ARRAY_JOB_ID
# %a -> SLURM_ARRAY_TASK_ID
#SBATCH --output=out/%A_out.out


MODELS=( $( ls models_all_params/ -1p ) )

cd Mesh2PPM

/users/felix.perfler/.conda/envs/Mesh2PPM_env/bin/python main.py /users/felix.perfler/models_all_params/${MODELS[$SLURM_ARRAY_TASK_ID-1]} 
```
