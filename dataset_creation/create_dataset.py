r"""Script to create a dataset."""
import os
import shutil
import uuid
import json
import numpy as np
from numpy.random import default_rng
from pyquaternion import Quaternion
from pandas import read_csv
import tqdm
from torch.utils.data import Dataset

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.blender_helpers import Ear

os.environ["OPENCV_IO_ENABLE_OPENEXR"]="1"
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"



def create_ppm_params(
    num_ears: int, ppm_params_labels: list,
    ppm_params_default: list, ppm_region_params_labels: list,
    dataset: Dataset, seed: int=None) -> dict:
    r"""Create a dictionary of PPM parameters.
    
    Args:
        num_ears (int): Number of ears to generate.
        ppm_params_labels (list): List of PPM parameter labels.
        ppm_params_default (list): List of default PPM parameter values.
        ppm_region_params_labels (list): List of PPM region parameter labels.
        dataset (Dataset): Dataset object.
        seed (int, optional): Seed for random number generator. Defaults to None.
        
    Returns:
        dict: Dictionary of PPM parameters.
    """
    if seed:
        np.random.seed(seed)

    ppm_params = []
    for i in range(num_ears):
        params = {}
        for i, param_label in enumerate(ppm_params_labels):
            rng = default_rng()
            if param_label in ppm_region_params_labels:
                if param_label in ['Shape_key_Crus_helicis-Prominence', \
                    'Shape_key_Fossa_triangularis-Depth', 'Shape_key_Tragus-Upper_dent', \
                    'Shape_key_Ear_canal-Diameter']:
                    if dataset == 'a':
                        params[param_label] = rng.uniform(-.1, .1)
                    elif dataset == 'b':
                        params[param_label] = rng.uniform(-.2, .2)
                    elif dataset == 'c':
                        params[param_label] = rng.uniform(-.4, .4)
                    elif dataset == 'd':
                        params[param_label] = rng.uniform(-1., 1.)
                    elif dataset == 'e':
                        params[param_label] = rng.uniform(-3., 3.)

                elif param_label in ['Shape_key_Cavum_conchae-Depth']:
                    if dataset == 'a':
                        params[param_label] = rng.uniform(-.075, .075)
                    elif dataset == 'b':
                        params[param_label] = rng.uniform(-.15, .15)
                    elif dataset == 'c':
                        params[param_label] = rng.uniform(-.3, .3)
                    elif dataset == 'd':
                        params[param_label] = rng.uniform(-.5, .1)
                    elif dataset == 'e':
                        params[param_label] = rng.uniform(-3., 3.)

                elif 'Shape_key' in param_label:
                    if dataset == 'a':
                        params[param_label] = rng.uniform(0, .1)
                    elif dataset == 'b':
                        params[param_label] = rng.uniform(0, .2)
                    elif dataset == 'c':
                        params[param_label] = rng.uniform(0, .4)
                    elif dataset == 'd':
                        params[param_label] = rng.uniform(0, 1.)
                    elif dataset == 'e':
                        params[param_label] = rng.uniform(-3., 3.)

                elif 'Location' in param_label:
                    if dataset == 'a':
                        params[param_label] = ppm_params_default[i] + rng.uniform(-.5, .5)
                    elif dataset == 'b':
                        params[param_label] = ppm_params_default[i] + rng.uniform(-1, 1)
                    elif dataset == 'c':
                        params[param_label] = ppm_params_default[i] + rng.uniform(-2, 2)
                    elif dataset == 'd':
                        params[param_label] = ppm_params_default[i] + rng.uniform(-1, 1)
                    elif dataset == 'e':
                        params[param_label] = ppm_params_default[i] + rng.uniform(-5, 5)


                elif 'Scale' in param_label:
                    if dataset == 'a':
                        params[param_label] = ppm_params_default[i] + rng.uniform(-.05, .05)
                    elif dataset == 'b':
                        params[param_label] = ppm_params_default[i] + rng.uniform(-.1, .1)
                    elif dataset == 'c':
                        params[param_label] = ppm_params_default[i] + rng.uniform(-.2, .2)
                    elif dataset == 'd':
                        params[param_label] = ppm_params_default[i] + rng.uniform(-.5, .5)
                    elif dataset == 'e':
                        params[param_label] = ppm_params_default[i] + rng.uniform(-.99, .99)

                elif 'Rotation' and 'W' in param_label:
                    if dataset == 'a':
                        theta = 1
                    elif dataset == 'b':
                        theta = 2
                    elif dataset == 'c':
                        theta = 4
                    elif dataset == 'd':
                        theta = 20
                    elif dataset == 'd':
                        theta = 90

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

                    params[param_label] = quaternion[0]
                    params[param_label[:-1]+'X'] = quaternion[1]
                    params[param_label[:-1]+'Y'] = quaternion[2]
                    params[param_label[:-1]+'Z'] = quaternion[3]

            else:
                params[param_label] = ppm_params_default[i]

        ppm_params.append(params)

    return ppm_params


class DataGenerator(Dataset):
    r"""Data generator for PPM dataset.

    Args:
        dataset (str): Dataset name.
        ppm_region_csv (str): Path to PPM region csv file.
        num_ears (int, optional): Number of ears to generate. Defaults to 10.
        resolution (int, optional): Resolution of generated images. Defaults to 256.
        multi_view (bool, optional): Generate multi-view images. Defaults to True.
        write_to_disk (bool, optional): Write images to disk. Defaults to True.
        write_to_disk_dir (str, optional): Directory to write images to. Defaults to 'out'.
        split_data (bool, optional): Split data into train, val, test. Defaults to False.
        params_only (bool, optional): Generate only PPM parameters. Defaults to False.
    """

    def __init__(
        self, dataset: str, ppm_region_csv: str,
        num_ears: int=10, resolution: int=256,
        multi_view: bool=True, write_to_disk: bool=True,
        write_to_disk_dir: str='out', split_data: bool=False,
        params_only: bool=False):

        self.num_ears = num_ears
        self.resolution = resolution
        self.multi_view = multi_view

        self.write_to_disk = write_to_disk
        self.write_to_disk_dir = write_to_disk_dir
        self.split_data = split_data
        # check if directory exists
        if not os.path.exists(self.write_to_disk_dir):
            self.make_dirs(split_data)
        else:
            print('WARNING: Directory already exists. Overwriting existing files.')
            shutil.rmtree(self.write_to_disk_dir)
            self.make_dirs(split_data)

        csv_data = read_csv('./resources/PPM_params_default_v1.csv', header=None)
        self.ppm_params_labels = csv_data.iloc[:,0].values
        self.ppm_params_default = csv_data.iloc[:,1].values

        ppm_params_region_labels = read_csv(
                                        f'./resources/{ppm_region_csv}.csv',
                                        header=None
                                    ).iloc[:,0].values

        self.ppm_params = create_ppm_params(
                                num_ears=self.num_ears,
                                ppm_params_labels=self.ppm_params_labels,
                                ppm_params_default=self.ppm_params_default,
                                ppm_region_params_labels=ppm_params_region_labels,
                                dataset=dataset
                            )

        phi_start = np.deg2rad(315)
        phi_end = np.deg2rad(225)

        radius = np.ones(25) * 145
        phi = np.linspace(phi_start,phi_end,5) # azimuth
        theta = np.linspace(np.deg2rad(50),np.deg2rad(-50),5) # elevation
        phi_theta = np.array(np.meshgrid(phi, theta)).T.reshape(-1,2)

        theta_m = np.concatenate((radius[:,np.newaxis],phi_theta), axis=1)
        # convert spherical to cartesian coordinates
        x, y, z = theta_m[:,0] * np.cos(theta_m[:,2]) * np.cos(theta_m[:,1]), \
            theta_m[:,0] * np.cos(theta_m[:,2]) * np.sin(theta_m[:,1]), \
            theta_m[:,0] * np.sin(theta_m[:,2])
        self.loc_cam = np.array([x, -y, z])
        self.loc_cam_ref = np.array([0, 72, 0])

        self.loc_cam = self.loc_cam + self.loc_cam_ref[:,np.newaxis]

        if split_data:
            self.num_train = int(self.num_ears * 0.8)
            self.num_val = int(self.num_train  * 0.1)
            self.num_train = self.num_train - self.num_val
            self.num_test = self.num_ears - self.num_train - self.num_val

        self.params_only = params_only

    def make_dirs(self, split_data):
        r"""Make directories to write images to.

        Args:
            split_data (bool): Split data into train, val, test.
        """
        os.makedirs(self.write_to_disk_dir)

        if split_data:
            os.makedirs(self.write_to_disk_dir+'/train')
            os.makedirs(self.write_to_disk_dir+'/train/img')
            os.makedirs(self.write_to_disk_dir+'/train/depth')
            os.makedirs(self.write_to_disk_dir+'/train/ppm_params')
            os.makedirs(self.write_to_disk_dir+'/train/pt_clouds')

            os.makedirs(self.write_to_disk_dir+'/val')
            os.makedirs(self.write_to_disk_dir+'/val/img')
            os.makedirs(self.write_to_disk_dir+'/val/depth')
            os.makedirs(self.write_to_disk_dir+'/val/ppm_params')
            os.makedirs(self.write_to_disk_dir+'/val/pt_clouds')

            os.makedirs(self.write_to_disk_dir+'/test')
            os.makedirs(self.write_to_disk_dir+'/test/img')
            os.makedirs(self.write_to_disk_dir+'/test/depth')
            os.makedirs(self.write_to_disk_dir+'/test/ppm_params')
            os.makedirs(self.write_to_disk_dir+'/test/pt_clouds')

        else:
            os.makedirs(self.write_to_disk_dir+'/img')
            os.makedirs(self.write_to_disk_dir+'/depth')
            os.makedirs(self.write_to_disk_dir+'/ppm_params')
            os.makedirs(self.write_to_disk_dir+'/pt_clouds')

    def __len__(self):
        return self.num_ears

    def __getitem__(self, idx):
        if self.write_to_disk:
            if idx < self.num_train and self.split_data:
                save_dir = self.write_to_disk_dir + '/train'
            elif idx < self.num_train + self.num_val and self.split_data:
                save_dir = self.write_to_disk_dir + '/val'
            elif idx < self.num_train + self.num_val + self.num_test and self.split_data:
                save_dir = self.write_to_disk_dir + '/test'
            else:
                save_dir = self.write_to_disk_dir

            # get random id
            random_id = uuid.uuid4()


        if self.params_only:

            if self.write_to_disk:
                np.save(os.path.join(
                    save_dir+'/ppm_params', 'ppm_params_{random_id}.npy'),
                    np.fromiter(self.ppm_params[idx].values(),
                    dtype=np.float32)
                )

            return {
                'ppm_params': self.ppm_params[idx]
            }
            
            
        ear = Ear()
        ear.set_ppm_params(self.ppm_params[idx])

        point_cloud = ear.get_pc()
        if self.multi_view:
            img = np.zeros((self.loc_cam.shape[1],self.resolution,self.resolution))
            depth = np.zeros((self.loc_cam.shape[1],self.resolution,self.resolution))
            for i in range(self.loc_cam.shape[1]):
                img_path, depth_path = ear.render(
                                            arg_res=self.resolution,
                                            cam_loc=self.loc_cam[:,i],
                                            cam_loc_ref=self.loc_cam_ref
                                        )
                img[i,...] = ear.get_image(img_path)
                depth[i,...] = ear.get_depth(depth_path)

        else:
            img_path, depth_path = ear.render(arg_res=self.resolution)
            img = ear.get_image(img_path)
            depth = ear.get_depth(depth_path)


        if self.write_to_disk:

            img = 255 * img
            img = img.astype(np.uint8)
            depth = 255 * depth
            depth = depth.astype(np.uint8)

            np.save(
                os.path.join(save_dir+'/img',
                f'img_{random_id}.npy'),
                img
            )

            np.save(
                os.path.join(save_dir+'/depth',
                f'depth_{random_id}.npy'),
                depth
            )

            np.save(os.path.join(
                save_dir+'/ppm_params',
                f'ppm_params_{random_id}.npy'),
                np.fromiter(self.ppm_params[idx].values(),
                dtype=np.float32)
            )

            np.save(os.path.join(
                save_dir+'/pt_clouds',
                f'point_cloud_{random_id}.npy'),
                point_cloud.astype(np.float32)
            )



        return {
            'img': img,
            'depth': depth,
            'ppm_params': self.ppm_params[idx],
            'point_cloud': point_cloud
        }

def main(args):
    r"""Main function."""
    dataset_name = args[1]
    dataset_save_path = args[2]
    params_only = args[3]
    ppm_region = args[4]

    if isinstance(params_only, str):
        params_only = json.loads(params_only.lower())

    data = DataGenerator(
                dataset_name[-1],
                ppm_region_csv=ppm_region,
                num_ears=int(dataset_name[:-1]),
                write_to_disk_dir=dataset_save_path,
                split_data=True,
                params_only=params_only
            )

    for i in tqdm.tqdm(range(len(data))):
        _ = data[i]


if __name__ == '__main__':
    import sys
    main(sys.argv)
