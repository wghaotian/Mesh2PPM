# Setup

The scripts require Pyhton 3.10 

## Dependencies

+ torch
+ pandas
+ numpy
+ cv2
+ timm
+ pyntcloud
+ pyquaternion
+ tqdm
+ bpy
+ BezierPPM

# Data creation

To create the data for training and validation run the script create_data.py. The arguments are as follows:

--output_path: Path to desired dataset save location
--num_train: Number of training samples
--num_test: Number of test samples
--num_val: Number of validation samples
--camera_jitter: Add camera jitter (Boolean)
--camera_offset: Add global camera offset to account for average head radius (Boolean)
--parameters_to_vary: PPM parameters to vary
--cam_radius: Camera radius of rendered images

# Model training

To train a model use the script train.py with its options.

# Model testing

THe script test.py can be used for testing a trained model. See script for options.
