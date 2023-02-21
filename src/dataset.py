r"""Dataset for Mesh2PPM."""
import os
import numpy as np
from torch.utils.data import Dataset
import torch
os.environ["OPENCV_IO_ENABLE_OPENEXR"]="1"

class Mesh2PPMDataset(Dataset):
    r"""Dataset for Mesh2PPM.

    Args:
        config (dict): Config file.
        dataset_type (str): Type of dataset. Can be 'train', 'val' or 'test'.
        return_file_identifier (bool): If True, the file_identifier of the image is returned.
    """

    def __init__(self, config: dict, dataset_type: str, return_file_identifier: bool=False):
        self.dataset_dir = config['datasets'][dataset_type]['dataset_dir']
        self.all_file_identifiers = []
        for file in os.listdir(self.dataset_dir+'/ppm_params'):
            self.all_file_identifiers.append(file[11:-4])

        self.ppm_params_full = config['ppm_params_labels_full']
        self.ppm_params_to_estimate = config['ppm_params_to_estimate']
        self.ppm_params_to_estimate_idx = [self.ppm_params_full.index(param)
                                            for param in self.ppm_params_to_estimate]

        self.depth = config['model']['params']['use_depth']
        self.point_cloud = config['datasets'][dataset_type]['point_cloud']
        self.return_file_identifier = return_file_identifier

    def __len__(self):
        return len(self.all_file_identifiers)

    def __getitem__(self, idx: int) -> torch.Tensor:
        file_identifier = self.all_file_identifiers[idx]

        out = {}

        img = np.load(os.path.join(self.dataset_dir+'/img', 'img_'+file_identifier+'.npy'))
        if img.dtype == np.uint8:
            img = img.astype(np.float32) / 255.0
        out['img'] = img.astype(np.float32)

        ppm_params = np.load(os.path.join(self.dataset_dir+'/ppm_params',
                                'ppm_params_'+file_identifier+'.npy')).astype(np.float32)
        out['ppm_params_full'] = ppm_params
        ppm_params_to_estimate = np.array([ppm_params[i] for i in self.ppm_params_to_estimate_idx])
        out['ppm_params'] = ppm_params_to_estimate

        if self.point_cloud:
            pt_cloud = np.load(os.path.join(self.dataset_dir+'/pt_clouds',
                                'point_cloud_'+file_identifier+'.npy'))
            out['pt_cloud'] = pt_cloud.astype(np.float32)
        if self.depth:
            depth = np.load(os.path.join(self.dataset_dir+'/depth',
                            'depth_'+file_identifier+'.npy'))
            if depth.dtype == np.uint8:
                depth = depth.astype(np.float32) / 255.0
            out['depth'] = depth.astype(np.float32)

        if self.return_file_identifier:
            out['fileID'] = file_identifier

        return out
