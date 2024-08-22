import os
import random
random.seed(0)
import argparse
import numpy as np
np.random.seed(0)
from bezierppm import BezierPPM
import uuid
from pyquaternion import Quaternion
from tqdm import tqdm
import bpy
from numpy.random import default_rng
import yaml

def get_camera_position(camera_jitter=False, cam_radius=0.18):

    radius = cam_radius * np.ones(25) if not camera_jitter else cam_radius + np.random.uniform(-0.02, 0.02, 25)
    phi    = np.linspace(np.deg2rad(45),np.deg2rad(135),5)  + (np.random.uniform(-np.deg2rad(10), np.deg2rad(10), 5) if camera_jitter else 0)
    theta  = np.linspace(np.deg2rad(50),np.deg2rad(-50),5)   + (np.random.uniform(-np.deg2rad(10), np.deg2rad(10), 5) if camera_jitter else 0)

    phi_theta = np.array(np.meshgrid(phi, theta)).T.reshape(-1,2)
    theta_m = np.concatenate((radius[:,np.newaxis],phi_theta), axis=1)

    # convert spherical to Cartesian coordinates
    x, y, z = theta_m[:,0] * np.cos(theta_m[:,2]) * np.cos(theta_m[:,1]), \
        theta_m[:,0] * np.cos(theta_m[:,2]) * np.sin(theta_m[:,1]), \
        theta_m[:,0] * np.sin(theta_m[:,2])#

    loc_cam = np.array([x, y, z])
    loc_cam_ref = np.array([0., 0., 0.])

    return loc_cam, loc_cam_ref

def create_parameter_csv(path, ppm_id):
    conversion_factor = 0.1923 # 1 unit corresponds to 0.1923 m in Blender
    rng = default_rng()
    
    all_parameters = BezierPPM().get_parameter_dict()
    
    for parameter in list(all_parameters.keys()):
        if 'Parent' in parameter:
            continue
        elif parameter in ['Crus helicis-Upper dent', \
            'Crus helicis-Lower dent',]:
            all_parameters[parameter] = rng.uniform(0, 1)

        elif 'Shape' in parameter:
            all_parameters[parameter] = rng.uniform(-1, 1)

        elif 'Location' in parameter:
            all_parameters[parameter] = conversion_factor * rng.uniform(-0.005, 0.005)

        elif 'Scale' in parameter:
            all_parameters[parameter] = rng.uniform(0.25, 1.75)

        elif 'Rotation' and 'W' in parameter:
            theta = 20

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
        for parameter, value in all_parameters.items():
            csvfile.write(f'{parameter},{value:e}\n')


def export_ppm(path, camera_jitter, cam_radius, depth_closest, depth_farthest):

    camera_positions, camera_position_reference = get_camera_position(camera_jitter, cam_radius)
    
    root_path = '/'.join(path.split('/')[:-2])
    ppm_id = path.split('/')[-1][:-4]
#     breakpoint()

    p=BezierPPM(from_csv_file=root_path+f'/parameters/{ppm_id}.csv')

    p.export_stl(root_path+f'/geometry/{ppm_id}.stl')

    light = bpy.data.objects['Area']
    light_power = 350000
    light.location = np.array([-0.01, 0.15, 0.1])

    light_location = list(light.location)

    os.mkdir(root_path+f'/images/{ppm_id}')
    os.mkdir(root_path+f'/depth/{ppm_id}')

    for i in range(camera_positions.shape[1]):
        p.render(
            file=root_path+f'/images/{ppm_id}/{i}',
            resolution=256,
            camera_location=camera_positions[:,i],
            camera_location_reference=camera_position_reference,
            depth_closest=depth_closest,#0.15
            depth_farthest=depth_farthest,#0.45
            light_location=light_location,
            light_power=light_power,
            depth=True
            )
        os.rename(root_path+f'/images/{ppm_id}/{i}.exr', root_path+f'/depth/{ppm_id}/{i}.exr')


def main(args):
    with open(args.configuration, 'r') as file:
        configuration = yaml.safe_load(file)
    OUTPUT_PATH = configuration['dataset']['output_path']
    NUM_TRAIN = configuration['dataset']['num_train']
    NUM_TEST = configuration['dataset']['num_test']
    NUM_VAL = configuration['dataset']['num_val']
    CAMERA_JITTER = configuration['dataset']['camera_jitter']
    CAM_RADIUS = configuration['dataset']['cam_radius']
    DEPTH_CLOSEST = configuration['dataset']['depth_closest']
    DEPTH_FARTHEST = configuration['dataset']['depth_farthest']

    TRAIN_DATA_PATH = OUTPUT_PATH + 'train' if OUTPUT_PATH[-1] == '/' else OUTPUT_PATH + '/train'
    TEST_DATA_PATH = OUTPUT_PATH + 'test' if OUTPUT_PATH[-1] == '/' else OUTPUT_PATH + '/test'
    VAL_DATA_PATH = OUTPUT_PATH + 'val' if OUTPUT_PATH[-1] == '/' else OUTPUT_PATH + '/val'

    if args.mode.lower() == 'create_parameter_files':
        print('Generating data...')
        
        if not os.path.exists(TRAIN_DATA_PATH):
            os.makedirs(TRAIN_DATA_PATH)
            os.makedirs(TRAIN_DATA_PATH + '/geometry')
            os.makedirs(TRAIN_DATA_PATH + '/parameters')
            os.makedirs(TRAIN_DATA_PATH + '/images')
            os.makedirs(TRAIN_DATA_PATH + '/depth')
        if not os.path.exists(TEST_DATA_PATH):
            os.makedirs(TEST_DATA_PATH)
            os.makedirs(TEST_DATA_PATH + '/geometry')
            os.makedirs(TEST_DATA_PATH + '/parameters')
            os.makedirs(TEST_DATA_PATH + '/images')
            os.makedirs(TEST_DATA_PATH + '/depth')
        if not os.path.exists(VAL_DATA_PATH):
            os.makedirs(VAL_DATA_PATH)
            os.makedirs(VAL_DATA_PATH + '/geometry')
            os.makedirs(VAL_DATA_PATH + '/parameters')
            os.makedirs(VAL_DATA_PATH + '/images')
            os.makedirs(VAL_DATA_PATH + '/depth')
        
        for _ in range(NUM_TRAIN):
            unique_id = uuid.uuid4()
            create_parameter_csv(TRAIN_DATA_PATH, unique_id)
        for _ in range(NUM_VAL):
            unique_id = uuid.uuid4()
            create_parameter_csv(VAL_DATA_PATH, unique_id)
        for _ in range(NUM_TEST):
            unique_id = uuid.uuid4()
            create_parameter_csv(TEST_DATA_PATH, unique_id)
    
    if args.mode.lower() == 'write_samples':
        print('Exporting data...')
        paths_to_csvs = [TRAIN_DATA_PATH + f"/parameters/{f}" for f in os.listdir(TRAIN_DATA_PATH+'/parameters')] +\
            [TEST_DATA_PATH + f"/parameters/{f}" for f in os.listdir(TEST_DATA_PATH+'/parameters')] +\
            [VAL_DATA_PATH + f"/parameters/{f}" for f in os.listdir(VAL_DATA_PATH+'/parameters')]
            
        print(f'Found {len(paths_to_csvs)} files to export.')
        
        for path_to_csv in paths_to_csvs[args.start_index:args.start_index+args.number_of_samples]:
            print(f"\texporting {path_to_csv}")
            export_ppm(path_to_csv, CAMERA_JITTER, CAM_RADIUS, DEPTH_CLOSEST, DEPTH_FARTHEST)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--configuration', type=str, required=True, help='Path to configuration file')
    parser.add_argument('--mode', type=str, required=True, help='Create csv parameter files (create_parameter_files), or export and render corresponding samples (write_samples)')
    parser.add_argument('--start_index', type=int, required=False, help='Start index for writing samples')
    parser.add_argument('--number_of_samples', type=int, required=False, help='Numbers of samples to be written from start_index')
    
    args = parser.parse_args()

    main(args)