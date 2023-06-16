import os
import numpy as np
import torch
import cv2
os.environ["OPENCV_IO_ENABLE_OPENEXR"]="1"
from pyntcloud import PyntCloud
from pandas import read_csv

class Mesh2PPMDataset(torch.utils.data.Dataset):
    def __init__(self, 
        dataset_dir,
        ppm_params_to_estimate,
        depth,
        return_point_cloud=False,
        return_id=False):
        
        self.dataset_dir = dataset_dir
        self.all_file_identifiers = []
        for file in os.listdir(self.dataset_dir+'/parameters'):
            self.all_file_identifiers.append(file[:-4])

        self.ppm_params_to_estimate = ppm_params_to_estimate

        self.depth = depth
        self.point_cloud = return_point_cloud
        self.return_id = return_id

    def __len__(self):
        return len(self.all_file_identifiers)
    
    def __getitem__(self, idx: int) -> dict:
        file_identifier = self.all_file_identifiers[idx]

        item = {}

        img = []
        for i in range(25):
            img.append(
                (cv2.normalize(
                    cv2.imread(self.dataset_dir+f'/images/{file_identifier}/{i}.png', 0),
                    None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
                ).astype(np.float32) / 255.0
                )
        if self.depth:
            for i in range(25):
                img.append(
                    cv2.cvtColor(
                        (cv2.normalize(
                            cv2.imread(self.dataset_dir+f'/depth/{file_identifier}/{i}.exr', cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH),
                            None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U))
                    , cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
                    )

        item['input'] = np.stack(img)

        if self.point_cloud:
            item['point_cloud'] = PyntCloud.from_file(self.dataset_dir+f'/geometry/{file_identifier}.ply').xyz

        
        parameters = read_csv(self.dataset_dir+f'/parameters/{file_identifier}.csv', header=None, index_col=0)

        item['parameters_target_full'] = np.array(parameters.to_numpy().flatten()).astype(np.float32)
        parameters_target = []
        for parameter in self.ppm_params_to_estimate:
            parameters_target.append(parameters.to_dict()[1][parameter])
        item['parameters_target'] = np.array(parameters_target).astype(np.float32)

        if self.return_id:
            item['id'] = file_identifier

        return item


class Mesh2PPMDataset_deprecated(torch.utils.data.Dataset):
    def __init__(self, 
        dataset_dir,
        ppm_params_to_estimate_idx,
        depth,
        return_point_cloud=False,
        return_id=False):
        
        self.dataset_dir = dataset_dir
        self.all_file_identifiers = []
        for file in os.listdir(self.dataset_dir+'/ppm_params'):
            self.all_file_identifiers.append(file[len('ppm_params_'):-4])

        self.ppm_params_to_estimate_idx = ppm_params_to_estimate_idx

        self.depth = depth
        self.point_cloud = return_point_cloud
        self.return_id = return_id

    def __len__(self):
        return len(self.all_file_identifiers)
    
    def __getitem__(self, idx: int) -> dict:
        file_identifier = self.all_file_identifiers[idx]

        item = {}
        img = np.load(os.path.join(self.dataset_dir+'/img', 'img_'+file_identifier+'.npy'))
        if img.dtype == np.uint8:
            img = img.astype(np.float32) / 255.0
        else:
            img = img.astype(np.float32)

        if self.depth:
            depth = np.load(os.path.join(self.dataset_dir+'/depth',
                            'depth_'+file_identifier+'.npy'))
            if depth.dtype == np.uint8:
                depth = depth.astype(np.float32) / 255.0
            else:
                depth = depth.astype(np.float32)

            item['input'] = torch.cat([img, depth], dim=1)
        else:
            item['input'] = img

        if self.point_cloud:
            item['point_cloud'] = np.load(os.path.join(self.dataset_dir+'/pt_clouds',
                                'point_cloud_'+file_identifier+'.npy')).astype(np.float32)
        
        parameters = read_csv(self.dataset_dir+f'/parameters/{file_identifier}.csv', header=None, index_col=0)


        ppm_params = np.load(os.path.join(self.dataset_dir+'/ppm_params',
                                'ppm_params_'+file_identifier+'.npy')).astype(np.float32)
        item['parameters_target_full'] = ppm_params
        ppm_params_to_estimate = np.array([ppm_params[i] for i in self.ppm_params_to_estimate_idx])
        item['parameters_target'] = ppm_params_to_estimate

        if self.return_id:
            item['id'] = file_identifier

        return item
