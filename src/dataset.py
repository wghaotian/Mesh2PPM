import os
import numpy as np
import torch
import cv2
os.environ["OPENCV_IO_ENABLE_OPENEXR"]="1"
from pyntcloud import PyntCloud
from pandas import read_csv
from BezierPPM import BezierPPM

class Mesh2PPMDataset(torch.utils.data.Dataset):
    def __init__(self, 
        dataset_dir,
        ppm_params_to_estimate,
        depth,
        num_cam_views=25,
        return_images=True,
        return_point_cloud=False,
        return_id=False):
        
        self.dataset_dir = dataset_dir
        self.all_file_identifiers = []
        for file in os.listdir(self.dataset_dir+'/parameters'):
            self.all_file_identifiers.append(file[:-4])

        self.ppm_params_to_estimate = ppm_params_to_estimate

        self.depth = depth
        self.num_cam_views = num_cam_views
        self.point_cloud = return_point_cloud
        self.return_id = return_id
        self.return_images = return_images

        if self.num_cam_views == 1:
            self.cam_view_selection = [12]
        elif self.num_cam_views == 3:
            self.cam_view_selection = [2, 12, 23]
        elif self.num_cam_views == 9:
            self.cam_view_selection = [0, 2, 4, 10, 12, 14, 20, 22, 24]
        elif self.num_cam_views == 25:
            self.cam_view_selection = list(range(25))
        else:
            raise ValueError('num_cam_views must be 1, 3, 9 or 25')
        
        self.location_parameters = [param for param in list(BezierPPM().get_parameter_dict().keys()) if 'Location' in param]

    def __len__(self):
        return len(self.all_file_identifiers)
    
    def __getitem__(self, idx: int) -> dict:
        file_identifier = self.all_file_identifiers[idx]

        item = {}

        if self.return_images:

            img = []

            for i in self.cam_view_selection:
                img.append(
                        cv2.imread(self.dataset_dir+f'/images/{file_identifier}/{i}.png', 0)
                    )
            if self.depth:
                for i in  self.cam_view_selection:
                    img.append(
                        cv2.imread(self.dataset_dir+f'/depth/{file_identifier}/{i}.exr', 0)
                        )

            item['input'] = np.stack(img).astype(np.float32) / 255.0

        if self.point_cloud:
            item['point_cloud'] = PyntCloud.from_file(self.dataset_dir+f'/geometry/{file_identifier}.ply').xyz

        parameters = read_csv(self.dataset_dir+f'/parameters/{file_identifier}.csv', header=None, index_col=0)

        parameters.loc[self.location_parameters] = parameters.loc[self.location_parameters] * 1000

        item['parameters_target_full'] = np.array(parameters.to_numpy().flatten()).astype(np.float32)
        parameters_target = []
        for parameter in self.ppm_params_to_estimate:
            parameters_target.append(parameters.to_dict()[1][parameter])
        item['parameters_target'] = np.array(parameters_target).astype(np.float32)

        if self.return_id:
            item['id'] = file_identifier

        return item
