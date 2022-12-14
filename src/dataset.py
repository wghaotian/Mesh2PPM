import cv2
from torch.utils.data import Dataset
import torch
import os
os.environ["OPENCV_IO_ENABLE_OPENEXR"]="1"
import pandas as pd
import torchvision
from torchvision import transforms
# import pyroexr
import numpy as np


class SonicomData(Dataset):
    def __init__(self, setname, datatype, img_size, viewmode, ear, scenario, label_list, overall_dataset_dir):
        """SONICOM Dataset of images for regression purposes (PPM-parameter estimation).
        Variables:
        <scenario> can be any of:   'pinna' to use the pinna-only image dataset
                                    'pinna_head' to use pinna-with-head image dataset
        <setname> can be any of:    'train' to use the training dataset
                                    'val' to use the validation dataset
                                    'test' to use the test dataset
        <datatype> can be any of:   'img' to specify images as input-data type
        <img_size> int to specify the image size in pixels (img_size x img_size)
        <viewmode> can be any of:   'single_view' to use a single camera perspective
                                    'multi_view' to use multiple camera perspectives (one-view-one-sample)
                                    'multi_view_tensor' to use multiple camera perspectives stored in single tensor (multi-view-one-sample)
                                    'multi_view_collage' to use 5x5 concatenated camera views (one-multi-view-one-sample)
                                    'multi_view_depth' to use multiple camera perspectives in single tensor including depth (multi-view-one-sample plus depth)
        <ear> can be any of:        'L' to specify the left-ear dataset
                                    'R' to specify the right-ear dataset
        <label_list> List of PPM-parameter names to be estimated by the CNN"""

        assert scenario in ['pinna','pinna_head']
        self.scenario = scenario

        assert setname in ['train','val','test']
        self.setname = setname

        assert datatype in ['img'] # img_plus_depth, mesh
        self.datatype = datatype

        assert type(img_size) == int
        self.img_size = img_size

        assert viewmode in ['single_view','multi_view','multi_view_tensor','multi_view_collage','multi_view_depth']
        self.viewmode = viewmode

        assert ear in ['L','R']
        self.ear = ear
        
        # Define dataset
        if scenario=='pinna_head':
            self.selected_dataset_dir = os.path.join(overall_dataset_dir, setname, 'img', viewmode, ear)
        else:
            if viewmode=='multi_view_tensor':
                self.selected_dataset_dir = os.path.join(overall_dataset_dir, setname, 'img', viewmode.rsplit('_',1)[0] +'_pinna_only', ear)
            elif viewmode=='multi_view_depth':
                self.selected_dataset_dir1 = os.path.join(overall_dataset_dir, setname, 'img', viewmode.rsplit('_',1)[0] +'_pinna_only', ear)
                self.selected_dataset_dir2 = os.path.join(overall_dataset_dir, setname, 'img_depth', 'exr', viewmode.rsplit('_',1)[0] +'_pinna_only', ear)
            else:
                self.selected_dataset_dir = os.path.join(overall_dataset_dir, setname, 'img', viewmode+'_pinna_only', ear)
        
        if viewmode!='multi_view_depth':
            self.all_filenames = os.listdir(self.selected_dataset_dir)
        else:
            self.all_filenames1 = os.listdir(self.selected_dataset_dir1)
            self.all_filenames2 = os.listdir(self.selected_dataset_dir2)

        # Collect unique filenames only to concatenate view-dependent samples later
        if viewmode=='multi_view_tensor':
            self.all_filenames = [str.rsplit('_', 1)[0] + '.png' for str in self.all_filenames]
            self.all_filenames = list(dict.fromkeys(self.all_filenames))
        elif viewmode=='multi_view_depth':
            self.all_filenames1 = [str.rsplit('_', 1)[0] + '.png' for str in self.all_filenames1]
            self.all_filenames1 = list(dict.fromkeys(self.all_filenames1))

            self.all_filenames2 = [str.rsplit('_', 1)[0] + '.exr' for str in self.all_filenames2]
            self.all_filenames2 = list(dict.fromkeys(self.all_filenames2))
        
        if scenario=='pinna_head':
            self.all_labels = pd.read_csv(os.path.join(overall_dataset_dir, setname, 
                                    'labels', viewmode, ear, 'PPM_' + ear + '_v1_0_0_plus_agg.csv'), 
                                    header=0, index_col=0)

        else: #scenario=='pinna':
            if self.viewmode=='single_view':
                self.all_labels = pd.read_csv(os.path.join(overall_dataset_dir, setname, 
                                    'labels', viewmode, ear, 'PPM_' + ear + '_v1_0_0_plus_agg_pinna_only.csv'), 
                                    header=0, index_col=0)
                self.num_in_chan = 1

            else:
                if viewmode=='multi_view_tensor':
                    self.all_labels = pd.read_csv(os.path.join(overall_dataset_dir, setname, 
                            'labels', viewmode.rsplit('_', 1)[0], ear, 'PPM_' + ear + '_v1_0_0_plus_agg.csv'), 
                            header=0, index_col=0)

                    # Collect unique filenames only
                    self.all_labels.index = [str.rsplit('_', 1)[0] + '.png' for str in self.all_labels.index]
                    self.all_labels = self.all_labels.drop_duplicates(keep='first')

                    self.num_in_chan = 25

                elif viewmode=='multi_view_depth':
                    self.all_labels1 = pd.read_csv(os.path.join(overall_dataset_dir, setname, 
                            'labels', viewmode.rsplit('_', 1)[0], ear, 'PPM_' + ear + '_v1_0_0_plus_agg.csv'), 
                            header=0, index_col=0)

                    # Collect unique filenames only
                    self.all_labels1.index = [str.rsplit('_', 1)[0] + '.png' for str in self.all_labels1.index]
                    self.all_labels1 = self.all_labels1.drop_duplicates(keep='first')

                    self.all_labels2 = self.all_labels1.copy()
                    self.all_labels2.index = [str.rsplit('_', 1)[0] + '_depth.exr' for str in self.all_labels2.index]

                    self.num_in_chan = 50

                else:
                    self.all_labels = pd.read_csv(os.path.join(overall_dataset_dir, setname, 
                                    'labels', viewmode, ear, 'PPM_' + ear + '_v1_0_0_plus_agg.csv'), 
                                    header=0, index_col=0)

                    self.num_in_chan = 1

        if viewmode=='multi_view_depth':
            self.all_labels_meanings = self.all_labels1.columns.values.tolist()
            self.all_labels_full1 = self.all_labels1.copy()
            self.all_labels_full2 = self.all_labels2.copy()
        else:
            self.all_labels_meanings = self.all_labels.columns.values.tolist()
            self.all_labels_full = self.all_labels.copy()

        # Fetch a subset of PPM parameters
        if label_list:
            if viewmode=='multi_view_depth':
                self.all_labels1 = self.all_labels1[label_list]
                self.all_labels2 = self.all_labels2[label_list]
            else:
                self.all_labels = self.all_labels[label_list]

        self.label_index = [self.all_labels_meanings.index(label) for label in label_list]      
        if viewmode=='multi_view_depth':
            self.label_meanings = self.all_labels1.columns.values.tolist()
            # self.label_meanings2 = self.all_labels2.columns.values.tolist()
        else:
            self.label_meanings = self.all_labels.columns.values.tolist()
    
    def __len__(self):
        """Return the total number of examples in this split, e.g. if
        self.setname=='train' then return the total number of examples
        in the training set"""
        
        if self.viewmode=='multi_view_depth':
            return len(self.all_filenames1)
        else:
            return len(self.all_filenames) 
        
    def __getitem__(self, idx):
        """Return the example at index [idx]. The example is a dict with keys
        'data' (value: Tensor for an RGB image) and 'label' (value: multi-hot
        vector as Torch tensor of gr truth class labels)."""

        if self.viewmode=='multi_view_depth':
            selected_filename1 = self.all_filenames1[idx]
            selected_filename2 = self.all_filenames2[idx]
        else:
            selected_filename = self.all_filenames[idx]

        transform = transforms.Compose([
                        transforms.ToTensor()
                    ])

        if self.viewmode in ['single_view','multi_view_collage']:
            # img = PIL.Image.open(os.path.join(self.selected_dataset_dir, selected_filename))
            img = cv2.imread(os.path.join(self.selected_dataset_dir, selected_filename), 0)
            # convert to 8-bit
            img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
            # resize
            img = cv2.resize(img, (self.img_size, self.img_size))
            img = transform(img)

        elif self.viewmode=='multi_view_tensor': # load all camera views per PPM sample
            img = []
            for cam_idx in range(25):
                img_temp = cv2.imread(os.path.join(self.selected_dataset_dir, selected_filename.rsplit('.png', 1)[0] +'_'+str(cam_idx)+'.png'), 0)
                # Convert to 8-bit
                img_temp = cv2.normalize(img_temp, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
                # Append image to list
                img.append(transform(img_temp))

            # Concatenate
            img = torch.cat(img)

        elif self.viewmode=='multi_view_depth': # load all camera views per PPM sample + depth information
            img = []
            depth = []
            for cam_idx in range(25):
                img_temp = cv2.imread(os.path.join(self.selected_dataset_dir1, selected_filename1.rsplit('.png', 1)[0] +'_'+str(cam_idx)+'.png'), 0)
                # Convert to 8-bit
                img_temp = cv2.normalize(img_temp, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
                # Append image to list
                img.append(transform(img_temp))

                depth_temp = cv2.imread(os.path.join(self.selected_dataset_dir2, selected_filename2.rsplit('.exr', 1)[0] +'_'+str(cam_idx)+'.exr'), cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
                
                # Convert to 8-bit and grayscale
                depth_temp = cv2.normalize(depth_temp, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
                depth_temp = cv2.cvtColor(depth_temp, cv2.COLOR_BGR2GRAY)

                # Append image to list
                depth.append(transform(depth_temp))

            # Concatenate image and depth image
            img_cat = torch.cat(img)
            depth_cat = torch.cat(depth)

            # img_comb = torch.cat((img_cat,depth_cat))
            # img = img_comb.view(img_cat.size()[0],img_cat.size()[1],img_cat.size()[1],2) # num_views x img_size x img_size x 2   

            img = torch.cat((img_cat,depth_cat))

        # Convert image to Tensor
        if self.scenario=='pinna_head':
            # Normalize using mean and std obtained from SONICOM dataset
            img = to_tensor_and_normalize(img,self.viewmode,self.ear)
            
        # Load labels
        if self.viewmode=='multi_view_depth':
            label = torch.Tensor(self.all_labels1.loc[self.all_filenames1[idx],:].values)
            all_labels = torch.Tensor(self.all_labels_full1.loc[self.all_filenames1[idx],:].values)
        else:
            label = torch.Tensor(self.all_labels.loc[self.all_filenames[idx],:].values)
            all_labels = torch.Tensor(self.all_labels_full.loc[self.all_filenames[idx],:].values)
        
        sample = {'data':img, #preprocessed image, for input into NN
                  'label':label,
                  'all_labels':all_labels,
                  'img':img,
                  #'img':img[12] if self.viewmode=='multi_view_tensor' else torch.squeeze(img), # for cost function
                  'img_idx':idx}

        return sample

def to_tensor_and_normalize(imagepil,viewmode,ear):
    """Convert image to torch Tensor and normalize using SONICOM training dataset
    mean and std"""

    if viewmode=='single_view':
        if ear=='L':
            ChosenTransforms = torchvision.transforms.Compose([torchvision.transforms.ToTensor(),
                    torchvision.transforms.Normalize(mean=0.737809769312637,std=0.134721839729194),])
        else: # 'R'
            ChosenTransforms = torchvision.transforms.Compose([torchvision.transforms.ToTensor(),
                    torchvision.transforms.Normalize(mean=0.713030200008109,std=0.161822747814093),])
    else: # 'multi_view', 'multi_view_collage'
        if ear=='L':
            ChosenTransforms = torchvision.transforms.Compose([torchvision.transforms.ToTensor(),
                    torchvision.transforms.Normalize(mean=0.708950586112333,std=0.146426089853159),])
        else: # 'R'
            ChosenTransforms = torchvision.transforms.Compose([torchvision.transforms.ToTensor(),
                    torchvision.transforms.Normalize(mean=0.730637423135302,std=0.146672280721956),])

    return ChosenTransforms(imagepil)

class SonicomDataNew(Dataset):

    def __init__(self, dataset_dir, estimate_global_params):
        self.dataset_dir = dataset_dir
        self.all_fileIDs = []
        for file in os.listdir(self.dataset_dir):
            if 'ppm_params' in file:
                self.all_fileIDs.append(file[11:-4])
        self.estimate_global_params = estimate_global_params

    def __len__(self):
        return len(self.all_fileIDs)

    def __getitem__(self, idx):
        fileID = self.all_fileIDs[idx]

        img = np.load(os.path.join(self.dataset_dir, 'img_'+fileID+'.npy'))
        depth = np.load(os.path.join(self.dataset_dir, 'depth_'+fileID+'.npy'))
        ppm_params = np.load(os.path.join(self.dataset_dir, 'ppm_params_'+fileID+'.npy'))
        pt_cloud = np.load(os.path.join(self.dataset_dir, 'point_cloud_'+fileID+'.npy'))

        if self.estimate_global_params:
            ppm_params = ppm_params
        else:
            ppm_params = ppm_params[10:]

        return {
            'img': img.astype(np.float32),
            'depth': depth.astype(np.float32),
            'ppm_params': ppm_params.astype(np.float32),
            'pt_cloud': pt_cloud.astype(np.float32),
        }


if __name__ == '__main__':
    import random
    import shutil
    import tqdm

    dataset_dir = '/Volumes/SONICOM/data'
    all_fileIDs = []
    for file in os.listdir(dataset_dir):
        if 'ppm_params' in file:
            all_fileIDs.append(file[11:-4])

    train_ids =  set(random.sample(all_fileIDs, np.ceil(len(all_fileIDs)*0.8).astype(int)))
    test_ids = set(all_fileIDs) - train_ids
    val_ids = set(random.sample(list(test_ids), np.ceil(len(test_ids)*0.2).astype(int)))
    test_ids = test_ids - val_ids

    train_ids = list(train_ids)
    val_ids = list(val_ids)
    test_ids = list(test_ids)

    os.mkdir('/Volumes/SONICOM/data_new')
    os.mkdir('/Volumes/SONICOM/data_new/train')
    os.mkdir('/Volumes/SONICOM/data_new/val')
    os.mkdir('/Volumes/SONICOM/data_new/test')
    for fileID in tqdm.tqdm(train_ids):
        for file in os.listdir(dataset_dir):
            if fileID in file:
                shutil.copy(os.path.join(dataset_dir, file), '/Volumes/SONICOM/data_new/train')

    for fileID in tqdm.tqdm(val_ids):
        for file in os.listdir(dataset_dir):
            if fileID in file:
                shutil.copy(os.path.join(dataset_dir, file), '/Volumes/SONICOM/data_new/val')

    for fileID in tqdm.tqdm(test_ids):
        for file in os.listdir(dataset_dir):
            if fileID in file:
                shutil.copy(os.path.join(dataset_dir, file), '/Volumes/SONICOM/data_new/test')