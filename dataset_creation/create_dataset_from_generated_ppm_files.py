r"""Create dataset from generated PPM files."""
import os
import tqdm
import numpy as np
from pandas import read_csv
from torch.utils.data import Dataset

from src.blender_helpers import Ear

os.environ["OPENCV_IO_ENABLE_OPENEXR"]="1"
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"

class DataGenerator(Dataset):
    r"""Dataset class for the generated samples from PPM files.
    
    Args:
        write_to_disk_dir (str): Path to the directory where the dataset will be saved.
        resolution (int): Resolution of the images.
        multi_view (bool): If True, the dataset will contain 25 images (5x5) of the ear.
        
    """

    def __init__(self, write_to_disk_dir, resolution=256, multi_view=True):
        self.resolution = resolution
        self.multi_view = multi_view

        self.write_to_disk_dir = write_to_disk_dir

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
        # self.loc_cam = np.array([x, y, z])
        self.loc_cam_ref = np.array([0, 72, 0])

        self.loc_cam = self.loc_cam + self.loc_cam_ref[:,np.newaxis]

        self.get_params()

        csv_data = read_csv('./resources/PPM_params_default_v1.csv', header=None)
        self.ppm_params_labels = csv_data.iloc[:,0].values

    def get_params(self):
        r"""Get the PPM parameters from the generated files."""
        self.ppm_params = []

        for dataset_type in ['train', 'test', 'val']:
            for ppm_file in os.listdir(self.write_to_disk_dir + f'/{dataset_type}/ppm_params'):
                self.ppm_params.append({
                    'params': np.load(
                        self.write_to_disk_dir + f'/{dataset_type}/ppm_params/'+ppm_file
                    ),
                    'dataset_type': dataset_type,
                    'id': ppm_file[11:-4]
                })


    def __len__(self):
        return len(self.ppm_params)

    def __getitem__(self, idx):

        if os.path.exists(os.path.join(
            self.write_to_disk_dir+f"/{self.ppm_params[idx]['dataset_type']}/img",
            f'img_{self.ppm_params[idx]["id"]}.npy')
        ):
            return None

        ear = Ear()
        ear.set_ppm_params({self.ppm_params_labels[i]: self.ppm_params[idx]['params'].tolist()[i]
            for i in range(len(self.ppm_params_labels))} )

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

        img = 255 * img
        img = img.astype(np.uint8)
        depth = 255 * depth
        depth = depth.astype(np.uint8)

        np.save(
                os.path.join(
                    self.write_to_disk_dir+f"/{self.ppm_params[idx]['dataset_type']}/img",
                    'img_{self.ppm_params[idx]["id"]}.npy'
                ),
                img
            )
        np.save(
                os.path.join(
                    self.write_to_disk_dir+f"/{self.ppm_params[idx]['dataset_type']}/depth",
                    f'depth_{self.ppm_params[idx]["id"]}.npy'
                ),
                depth
            )
        np.save(
                os.path.join(
                    self.write_to_disk_dir+ f"/{self.ppm_params[idx]['dataset_type']}/pt_clouds",
                    f'point_cloud_{self.ppm_params[idx]["id"]}.npy'
                ),
                point_cloud.astype(np.float32)
            )

        return {
            'img': img,
            'depth': depth,
            'ppm_params': self.ppm_params[idx]['params'],
            'point_cloud': point_cloud
        }

def main(args):
    """Main function."""
    dataset = DataGenerator(args[1])
    start_idx = int(args[2])
    end_idx = int(args[3])

    for i in tqdm.tqdm(range(start_idx, end_idx)):
        _ = dataset[i]


if __name__ == '__main__':
    import sys
    main(sys.argv)
