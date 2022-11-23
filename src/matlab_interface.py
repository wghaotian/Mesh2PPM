import os
from subprocess import DEVNULL, STDOUT, check_call
import cv2
from scipy.io import loadmat, savemat
from torchvision.io import read_image
import torch
import numpy as np
import pandas as pd
from torchvision import transforms


class MatlabInterface:
    """Interface to matlab scripts.
    """

    def __init__(self, matlab_installation_path, verbose=1, *args):
        """Constructor.
        """

        self.matlab_installation_path = matlab_installation_path

        self.verbose = verbose

    def run(self, script, *args):
        """Run the matlab script with the given arguments.
        """

        if self.verbose > 0:
            stdout = None
        else:
            stdout = DEVNULL
        check_call([self.matlab_installation_path, '-nodisplay', '-nojvm', '-nosplash', '-nodesktop', '-r', "try, run('%s'), catch, exit(1), end, exit(0);" % script], stdout=stdout, stderr=STDOUT)
    
    def create_img_from_ppm(self, ppm_params,  isotrop=True, *args):

        if len(ppm_params.shape) == 2:
            img = []
        
            for i in range(ppm_params.shape[0]):
                val_cell = loadmat('matlab_data/val_cell.mat')['val_cell']
                if isotrop:
                    params = np.concatenate([ppm_params[i,:154], np.repeat(ppm_params[i,154:], 3)])
                for j, param in enumerate(params):
                    val_cell[j][0][0][0] = param

                savemat('matlab_data/val_cell.mat', {'val_cell':val_cell})

                self.run('./src/ppm2png.m', self.verbose, *args)


                img_tmp = cv2.imread('PPM/result/img/1.png', 0)
                # convert to 8-bit
                img_tmp = cv2.normalize(img_tmp, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
                # top tensor
                img.append(torch.from_numpy(img_tmp))

            
            img = torch.stack(img)
        
        else:
            val_cell = loadmat('matlab_data/val_cell.mat')['val_cell']
            if isotrop:
                ppm_params = np.concatenate([ppm_params[:154], np.repeat(ppm_params[154:], 3)])
            for i, ppm_param in enumerate(ppm_params):
                val_cell[i][0][0][0] = ppm_param

            savemat('matlab_data/val_cell.mat', {'val_cell':val_cell})

            self.run('/Users/felixperfler/Documents/ISF/Mesh2PPM/src/ppm2png.m', self.verbose, *args)

            img = cv2.imread('PPM/result/img/1.png', 0)
            # convert to 8-bit
            img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)

        return img


if __name__ == "__main__":
    matlab_interface = MatlabInterface('/Applications/MATLAB_R2022b.app/bin/matlab', '/Applications/Blender.app/Contents/MacOS/Blender', '/Users/felixperfler/Documents/ISF/Mesh2PPM/PPM')
    import time

    ppm_index = 0
    val_cell = loadmat('/Users/felixperfler/Documents/ISF/Mesh2PPM/matlab_data/val_cell.mat')['val_cell']
    val_cell[ppm_index][0][0][0] = 1

    savemat('/Users/felixperfler/Documents/ISF/Mesh2PPM/matlab_data/val_cell.mat', {'val_cell':val_cell})
    
    t0=time.perf_counter()
    matlab_interface.run('/Users/felixperfler/Documents/ISF/Mesh2PPM/src/ppm2png.m', verbose=1)
    t1=time.perf_counter()

    print(t1-t0)