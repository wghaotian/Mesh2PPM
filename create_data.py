import os
import random
import argparse
import numpy as np
from bezierppm import BezierPPM
import uuid
from pyquaternion import Quaternion
from tqdm import tqdm
import bpy

from numpy.random import default_rng

def get_camera_position(camera_jitter=False, camera_offset=False, cam_radius=0.18):

    radius = cam_radius * np.ones(25) if not camera_jitter else cam_radius + np.random.uniform(-0.02, 0.02, 25)
    phi    = np.linspace(np.deg2rad(45),np.deg2rad(135),5)  + (np.random.uniform(-np.deg2rad(10), np.deg2rad(10), 5) if camera_jitter else 0)
    theta  = np.linspace(np.deg2rad(50),np.deg2rad(-50),5)   + (np.random.uniform(-np.deg2rad(10), np.deg2rad(10), 5) if camera_jitter else 0)

    phi_theta = np.array(np.meshgrid(phi, theta)).T.reshape(-1,2)
    theta_m = np.concatenate((radius[:,np.newaxis],phi_theta), axis=1)

    # convert spherical to Cartesian coordinates
    x, y, z = theta_m[:,0] * np.cos(theta_m[:,2]) * np.cos(theta_m[:,1]), \
        theta_m[:,0] * np.cos(theta_m[:,2]) * np.sin(theta_m[:,1]), \
        theta_m[:,0] * np.sin(theta_m[:,2])#

    if camera_offset:
        x_offset = 0.002491701
        y_offset = 0.066803074
        z_offset = 0.002296861
        loc_cam = np.array([x + x_offset, y + y_offset, z + z_offset])
        loc_cam_ref = np.array([x_offset, y_offset, z_offset])
    else:
        loc_cam = np.array([x, y, z])
        loc_cam_ref = np.array([0., 0., 0.])

    return loc_cam, loc_cam_ref

def create_parameter_csv(path, ppm_id, all_parameters, parameters_to_vary):
    conversion_factor = 0.1923 # 1 unit corresponds to 0.1923 m in Blender
    rng = default_rng()
    for parameter in parameters_to_vary:
        if parameter in ['Crus_helicis-Upper_dent', \
            'Crus_helicis-Lower_dent',]:
            all_parameters[parameter] = rng.uniform(0, 1)

        elif 'Shape_key' in parameter:
            all_parameters[parameter] = rng.uniform(-1, 1)

        elif 'Location_Parent-Bendy' in parameter:
            # draw random point from a Cartesian-coordinate distribution inside a spherical volume of radius r
            r = conversion_factor * 0.01
            while True:
                x, y, z = rng.uniform(-r, r, 3)
                if x**2 + y**2 + z**2 <= r**2:
                    break
          
            if 'X' in parameter:
                all_parameters[parameter] = x - 0.003408 
            elif 'Y' in parameter:
                all_parameters[parameter] = y + 0.000479
            elif 'Z' in parameter:
                all_parameters[parameter] = z + 0.012394

        elif 'Location' in parameter:
            all_parameters[parameter] = conversion_factor * rng.uniform(-0.005, 0.005)

        elif 'Scale_Parent-Bendy' in parameter:
            all_parameters[parameter] = rng.uniform(0.8, 1.2)

        elif 'Scale' in parameter:
            all_parameters[parameter] = rng.uniform(0.25, 1.75)

        elif 'Rotation' and 'W' in parameter:
            if 'Parent-Bendy' in parameter:
                theta = 10
            else:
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


def export_ppm(path, ppm_id, camera_jitter, camera_offset, cam_radius, depth_closest, depth_farthest):

    camera_positions, camera_position_reference = get_camera_position(camera_jitter, camera_offset, cam_radius)

    p=BezierPPM(from_csv_file=path+f'/parameters/{ppm_id}.csv')

    p.export_ply(path+f'/geometry/{ppm_id}.ply')

    light = bpy.data.objects['Area']
    light.location = np.array([-0.01, 0.15, 0.1])
    if camera_offset:
        # shift light source in global  as done for Parent-Bendy
        light.location[0] += 0.002491701
        light.location[1] += 0.066803074
        light.location[2] += 0.002296861

    light_location = list(light.location)

    os.mkdir(path+f'/images/{ppm_id}')
    os.mkdir(path+f'/depth/{ppm_id}')

    for i in range(camera_positions.shape[1]):
        p.render(
            resolution=256,
            camera_location=camera_positions[:,i],
            camera_location_reference=camera_position_reference,
            depth_closest=depth_closest,#0.15
            depth_farthest=depth_farthest,#0.45
            light_location=light_location,
            file_path=path+f'/images/{ppm_id}',
            file_name=f'{i}',
            depth=True
            )
        os.rename(path+f'/images/{ppm_id}/{i}.exr', path+f'/depth/{ppm_id}/{i}.exr')


def main(args):

    OUTPUT_PATH = args.output_path
    NUM_TRAIN = args.num_train
    NUM_TEST = args.num_test
    NUM_VAL = args.num_val
    CAMERA_OFFSET = args.camera_offset
    CAMERA_JITTER = args.camera_jitter
    PARAMETERS_TO_VARY = args.parameters_to_vary
    CAM_RADIUS = args.cam_radius
    DEPTH_CLOSEST = args.depth_closest
    DEPTH_FARTHEST = args.depth_farthest

    if not CAMERA_JITTER and PARAMETERS_TO_VARY=='all_local':
        seed = 0
    elif not CAMERA_JITTER and PARAMETERS_TO_VARY=='all':
        seed = 1
    elif CAMERA_JITTER and PARAMETERS_TO_VARY=='all_local':
        seed = 2
    elif CAMERA_JITTER and PARAMETERS_TO_VARY=='all':
        seed = 3

    np.random.seed(seed)
    random.seed(seed)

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

    ppm_full = list(BezierPPM().get_parameter_dict().keys())
    if PARAMETERS_TO_VARY.lower() == 'all':
        ppm_parameters_to_vary = [item for item in ppm_full]
    elif PARAMETERS_TO_VARY.lower() == 'all_local':
        ppm_parameters_to_vary = [item for item in ppm_full if 'Parent' not in item]
    elif PARAMETERS_TO_VARY.lower() == 'location':
        ppm_parameters_to_vary = [item for item in ppm_full if 'Location' in item and 'Parent' not in item]
    elif PARAMETERS_TO_VARY.lower() == 'rotation':
        ppm_parameters_to_vary = [item for item in ppm_full if 'Rotation' in item and 'Parent' not in item]
    elif PARAMETERS_TO_VARY.lower() == 'scale':
        ppm_parameters_to_vary = [item for item in ppm_full if 'Scale' in item and 'Parent' not in item]
    elif PARAMETERS_TO_VARY.lower() == 'shape_keys':
        ppm_parameters_to_vary = [item for item in ppm_full if 'Shape_key' in item]
    else:
        raise Exception('Invalid parameter type. Must be one of: all, location, rotation, scale, shape_keys')

    ppm_default = BezierPPM().get_parameter_dict()

    print('Generating data...')
    for _ in range(NUM_TRAIN):
        unique_id = uuid.uuid4()
        create_parameter_csv(TRAIN_DATA_PATH, unique_id, ppm_default, ppm_parameters_to_vary)

    if NUM_VAL:
        for _ in range(NUM_VAL):
            unique_id = uuid.uuid4()
            create_parameter_csv(VAL_DATA_PATH, unique_id, ppm_default, ppm_parameters_to_vary)

    if NUM_TEST:
        for _ in range(NUM_TEST):
            unique_id = uuid.uuid4()
            create_parameter_csv(TEST_DATA_PATH, unique_id, ppm_default, ppm_parameters_to_vary)

    print('Exporting data...')
    for ppm_id in tqdm(os.listdir(TRAIN_DATA_PATH + '/parameters')):
        export_ppm(TRAIN_DATA_PATH, ppm_id[:-4], CAMERA_JITTER, CAMERA_OFFSET, CAM_RADIUS, DEPTH_CLOSEST, DEPTH_FARTHEST)

    if NUM_VAL:
        for ppm_id in tqdm(os.listdir(VAL_DATA_PATH + '/parameters')):
            export_ppm(VAL_DATA_PATH, ppm_id[:-4], CAMERA_JITTER, CAMERA_OFFSET, CAM_RADIUS, DEPTH_CLOSEST, DEPTH_FARTHEST)

    if NUM_TEST:
        for ppm_id in tqdm(os.listdir(TEST_DATA_PATH + '/parameters')):
            export_ppm(TEST_DATA_PATH, ppm_id[:-4], CAMERA_JITTER, CAMERA_OFFSET, CAM_RADIUS, DEPTH_CLOSEST, DEPTH_FARTHEST)



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_path', type=str, required=True, help='Path to dataset')
    parser.add_argument('--num_train', type=int, default=9000, required=True, help='Number of training samples')
    parser.add_argument('--num_test', type=int, default=1000, help='Number of test samples')
    parser.add_argument('--num_val', type=int, required=False, help='Number of validation samples')
    parser.add_argument('--camera_jitter', action=argparse.BooleanOptionalAction, help='Add camera jitter')
    parser.add_argument('--camera_offset', action=argparse.BooleanOptionalAction, help='Add global camera offset to account for average head radius')
    parser.add_argument('--parameters_to_vary', type=str, default='all', help='Parameters to vary')
    parser.add_argument('--cam_radius', type=float, default=0.18, help='Camera radius')
    parser.add_argument('--depth_closest', type=float, default=0.0, help='Closest depth information (from camera position)')
    parser.add_argument('--depth_farthest', type=float, default=0.25, help='Farthest depth information (from camera position)')
    args = parser.parse_args()

    main(args)
