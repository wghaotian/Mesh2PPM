import os
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import cv2
import trimesh
import csv
from pandas import read_csv

class Mesh2PPMDataset(torch.utils.data.Dataset):
    def __init__(self,
        dataset_dir,
        depth,
        num_cam_views=25,):

        self.dataset_dir = dataset_dir
        self.all_file_identifiers = []
        for file in os.listdir(self.dataset_dir+'/parameters'):
            self.all_file_identifiers.append(file[:-4])

        self.depth = depth
        self.num_cam_views = num_cam_views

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
            
        self.all_parameters = []
        with open(f'{PROJECT_ROOT}/configurations/PPM Parameters.csv', mode ='r') as file:
          csvFile = csv.reader(file)
          for lines in csvFile:
            self.all_parameters.append(lines[0])

        self.location_parameters = [param for param in self.all_parameters if 'Location' in param and 'Parent' not in param]
        self.location_global_parameters = [param for param in self.all_parameters if 'Location' in param and 'Parent' in param]
        
        self.rotation_parameters = [param for param in self.all_parameters if 'Rotation' in param and 'Parent' not in param]
        self.rotation_global_parameters = [param for param in self.all_parameters if 'Rotation' in param and 'Parent' in param]

        self.scale_parameters = [param for param in self.all_parameters if 'Scale' in param and 'Parent' not in param]
        self.scale_global_parameters = [param for param in self.all_parameters if 'Scale' in param and 'Parent' in param]
        
        self.shape_parameters = [param for param in self.all_parameters if 'Shape' in param]

    def __len__(self):
        return len(self.all_file_identifiers)

    def __getitem__(self, idx: int) -> dict:
        file_identifier = self.all_file_identifiers[idx]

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

        model_input = np.stack(img).astype(np.float32) / 255.0

        point_cloud = trimesh.load(self.dataset_dir+f'/geometry/{file_identifier}.stl').vertices

        parameters = read_csv(self.dataset_dir+f'/parameters/{file_identifier}.csv', header=None, index_col=0)

        parameters.loc[self.location_parameters] = parameters.loc[self.location_parameters] * 1000


        location_parameters = np.array(parameters.loc[self.location_parameters], dtype=np.float32)
        location_global_parameters = np.array(parameters.loc[self.location_global_parameters], dtype=np.float32)
                
        rotation_parameters = np.array(parameters.loc[self.rotation_parameters], dtype=np.float32)
        rotation_global_parameters = np.array(parameters.loc[self.rotation_global_parameters], dtype=np.float32)
         
        scale_parameters = np.array(parameters.loc[self.scale_parameters], dtype=np.float32)
        scale_global_parameters = np.array(parameters.loc[self.scale_global_parameters], dtype=np.float32)
         
        shape_parameters = np.array(parameters.loc[self.shape_parameters], dtype=np.float32)
          
        return model_input, \
            {'location': location_parameters,'location_global': location_global_parameters, 'rotation': rotation_parameters, 'rotation_global': rotation_global_parameters,\
            'shape': shape_parameters, 'scale': scale_parameters, 'scale_global': scale_global_parameters}, \
            point_cloud, \
            file_identifier
