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
- Pandas
- pyquaternion (use pip)
- tensorboardX (use pip)
- timm (use pip)

tested with python 3.10

## Usage
call `python main.py` with the folder containing the config.toml file. This directory will be used for saving the model weights and tensorboard logs.
