import sys
import os
import random
import argparse
import numpy as np
import pandas as pd
from pandas import read_csv
from ppm import PPM
import uuid
from pyquaternion import Quaternion
from tqdm import tqdm

# set seed
random.seed(0)
np.random.seed(0)

from numpy.random import default_rng

def get_camera_postion(camera_jitter=False):

    radius = 145 * np.ones(25) if not camera_jitter else 145 + np.random.uniform(-20, 20, 25)
    phi    = np.linspace(np.deg2rad(315),np.deg2rad(225),5)  + (np.random.uniform(-np.deg2rad(15), np.deg2rad(15), 5) if camera_jitter else 0)
    theta  = np.linspace(np.deg2rad(50),np.deg2rad(-50),5)   + (np.random.uniform(-np.deg2rad(15), np.deg2rad(15), 5) if camera_jitter else 0)
    
    phi_theta = np.array(np.meshgrid(phi, theta)).T.reshape(-1,2)
    theta_m = np.concatenate((radius[:,np.newaxis],phi_theta), axis=1)

    # convert spherical to cartesian coordinates
    x, y, z = theta_m[:,0] * np.cos(theta_m[:,2]) * np.cos(theta_m[:,1]), \
        theta_m[:,0] * np.cos(theta_m[:,2]) * np.sin(theta_m[:,1]), \
        theta_m[:,0] * np.sin(theta_m[:,2])
    loc_cam = np.array([x, -y, z])
    loc_cam_ref = np.array([0., 72., 0.])

    return loc_cam + loc_cam_ref[:,np.newaxis], loc_cam_ref

def create_parameter_csv(path, ppm_id, all_parameters, parameters_to_vary):
    rng = default_rng()
    for parameter in parameters_to_vary:
        if parameter in ['Shape_key_Crus_helicis-Prominence', \
            'Shape_key_Fossa_triangularis-Depth', 'Shape_key_Tragus-Upper_dent', \
            'Shape_key_Ear_canal-Diameter']:
            all_parameters[parameter] = rng.uniform(-1, 1)

        elif parameter in ['Shape_key_Cavum_conchae-Depth']:
            all_parameters[parameter] = rng.uniform(-0.5, 1)

        elif 'Shape_key' in parameter:
            all_parameters[parameter] = rng.uniform(0, 1)
        
        elif 'Location_Parent-Bendy' in parameter:
            all_parameters[parameter] = rng.uniform(-0.1, 0.1)
       
        elif 'Location' in parameter:
            all_parameters[parameter] = rng.uniform(-1.5, 1.5)
        
        elif 'Scale_Parent-Bendy' in parameter:
            all_parameters[parameter] = rng.uniform(0.9, 1.1)
        
        elif 'Scale' in parameter:
            all_parameters[parameter] = rng.uniform(0.1, 1.7)

        elif 'Rotation' and 'W' in parameter:
            if 'Parent-Bendy' in parameter:
                theta = 10
            else:
                theta = 60

            theta_x = np.deg2rad(rng.uniform(-theta, theta))
            theta_y = np.deg2rad(rng.uniform(-theta, theta))
            theta_z = np.deg2rad(rng.uniform(-theta, theta))
            rotation_x = np.array([[1, 0, 0],
                                [0, np.cos(theta_x), -np.sin(theta_x)],
                                [0, np.sin(theta_x), np.cos(theta_x)]])
            rotation_y = np.array([[np.cos(theta_y), 0, np.sin(theta_y)],
                                [0, 1, 0],
                                [-np.sin(theta_y), 0, np.cos(theta_y)]])
            rotation_z = np.array([[np.cos(theta_z), -np.sin(theta_z), 0],
                                [np.sin(theta_z), np.cos(theta_z), 0],
                                [0, 0, 1]])

            rotation = rotation_z @ rotation_y @ rotation_x
            quaternion = Quaternion(matrix=rotation)

            all_parameters[parameter] = quaternion[0]
            all_parameters[parameter[:-1]+'X'] = quaternion[1]
            all_parameters[parameter[:-1]+'Y'] = quaternion[2]
            all_parameters[parameter[:-1]+'Z'] = quaternion[3]

    csv_file = path + f'/parameters/{ppm_id}.csv'

    with open(csv_file, 'w') as csvfile:
        for parameter, vaule in all_parameters.items():
            csvfile.write(f'{parameter},{vaule}\n')


def export_ppm(path, ppm_id, camera_jitter=False):
    camera_postions, camera_position_reference = get_camera_postion(camera_jitter)
    p=PPM(from_csv_file=path+f'/parameters/{ppm_id}.csv')

    p.export_ply(path+f'/geometry/{ppm_id}.ply')
    
    os.mkdir(path+f'/images/{ppm_id}')
    os.mkdir(path+f'/depth/{ppm_id}')

    for i in range(camera_postions.shape[1]):
        p.render(resolution=256, cam_loc=camera_postions[:,i], filepath=path+f'/images/{ppm_id}', filename=f'{i}', depth=True, cam_loc_ref=camera_position_reference)
        os.rename(path+f'/images/{ppm_id}/{i}.exr', path+f'/depth/{ppm_id}/{i}.exr')


def main(args):
    
    OUTPUT_PATH = args.output_path
    NUM_TRAIN = args.num_train
    NUM_TEST = args.num_test
    NUM_VAL = args.num_val
    CAMERA_JITTER = args.camera_jitter
    PARAMETERS_TO_VARY = args.parameters_to_vary

    TRAIN_DATA_PATH = OUTPUT_PATH + 'train' if OUTPUT_PATH[-1] == '/' else OUTPUT_PATH + '/train'
    if not os.path.exists(TRAIN_DATA_PATH):
        os.makedirs(TRAIN_DATA_PATH)
        os.makedirs(TRAIN_DATA_PATH + '/geometry')
        os.makedirs(TRAIN_DATA_PATH + '/parameters')
        os.makedirs(TRAIN_DATA_PATH + '/images')
        os.makedirs(TRAIN_DATA_PATH + '/depth')

    
    if NUM_TEST:
        TEST_DATA_PATH = OUTPUT_PATH + 'test' if OUTPUT_PATH[-1] == '/' else OUTPUT_PATH + '/test'
        if not os.path.exists(TEST_DATA_PATH):
            os.makedirs(TEST_DATA_PATH)
            os.makedirs(TEST_DATA_PATH + '/geometry')
            os.makedirs(TEST_DATA_PATH + '/parameters')
            os.makedirs(TEST_DATA_PATH + '/images')
            os.makedirs(TEST_DATA_PATH + '/depth')

    if NUM_VAL:
        VAL_DATA_PATH = OUTPUT_PATH + 'val' if OUTPUT_PATH[-1] == '/' else OUTPUT_PATH + '/val'
        if not os.path.exists(VAL_DATA_PATH):
            os.makedirs(VAL_DATA_PATH)
            os.makedirs(VAL_DATA_PATH + '/geometry')
            os.makedirs(VAL_DATA_PATH + '/parameters')
            os.makedirs(VAL_DATA_PATH + '/images')
            os.makedirs(VAL_DATA_PATH + '/depth')

    ppm_full = read_csv('resources/PPM_params_default_v1.csv', header=None, index_col=0).to_dict()[1]
    if PARAMETERS_TO_VARY.lower() == 'all':
        ppm_parameters_to_vary = [item[0] for item in read_csv('resources/PPM_params_default_v1.csv', header=None).values]
    elif PARAMETERS_TO_VARY.lower() == 'all_local':
        ppm_parameters_to_vary = [item[0] for item in read_csv('resources/PPM_params_all.csv', header=None).values]
    elif PARAMETERS_TO_VARY.lower() == 'location':
        ppm_parameters_to_vary = [item[0] for item in read_csv('resources/PPM_params_location.csv', header=None).values]
    elif PARAMETERS_TO_VARY.lower() == 'rotation':
        ppm_parameters_to_vary = [item[0] for item in read_csv('resources/PPM_params_rotation.csv', header=None).values]
    elif PARAMETERS_TO_VARY.lower() == 'scale':
        ppm_parameters_to_vary = [item[0] for item in read_csv('resources/PPM_params_scale.csv', header=None).values]
    elif PARAMETERS_TO_VARY.lower() == 'shape_keys':
        ppm_parameters_to_vary = [item[0] for item in read_csv('resources/PPM_params_shape_keys.csv', header=None).values]
    else:
        raise Exception('Invalid parameter type. Must be one of: all, location, rotation, scale, shape_keys')

    print('Generating data...')
    for _ in range(NUM_TRAIN):
        unique_id = uuid.uuid4()
        create_parameter_csv(TRAIN_DATA_PATH, unique_id, ppm_full, ppm_parameters_to_vary)

    if NUM_TEST:
        for _ in range(NUM_TEST):
            unique_id = uuid.uuid4()
            create_parameter_csv(TEST_DATA_PATH, unique_id, ppm_full, ppm_parameters_to_vary)
    
    if NUM_VAL:
        for _ in range(NUM_VAL):
            unique_id = uuid.uuid4()
            create_parameter_csv(VAL_DATA_PATH, unique_id, ppm_full, ppm_parameters_to_vary)

    print('Exporting data...')
    for ppm_id in tqdm(os.listdir(TRAIN_DATA_PATH + '/parameters')):
        export_ppm(TRAIN_DATA_PATH, ppm_id[:-4], CAMERA_JITTER)

    if NUM_TEST:
        for ppm_id in tqdm(os.listdir(TEST_DATA_PATH + '/parameters')):
            export_ppm(TEST_DATA_PATH, ppm_id[:-4], CAMERA_JITTER)

    if NUM_VAL:
        for ppm_id in tqdm(os.listdir(VAL_DATA_PATH + '/parameters')):
            export_ppm(VAL_DATA_PATH, ppm_id[:-4], CAMERA_JITTER)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_path', type=str, required=True, help='Path to dataset')
    parser.add_argument('--num_train', type=int, default=9000, required=True, help='Number of training samples')
    parser.add_argument('--num_test', type=int, default=1000, help='Number of test samples')
    parser.add_argument('--num_val', type=int, required=False, help='Number of validation samples')
    parser.add_argument('--camera_jitter', type=bool, default=False, help='Add camera jitter')
    parser.add_argument('--parameters_to_vary', type=str, default='all', help='Parameters to vary')
    args = parser.parse_args()

    main(args)