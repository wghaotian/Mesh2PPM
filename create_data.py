import sys
import os
import random
import argparse
import numpy as np
from ppm import PPM

# set seed
random.seed(0)
np.random.seed(0)

def create_parameter_csv():
    # create csv file for parameters
    pass

def export_ppm(path, ppm_id):
    p=PPM(from_csv_file=path+f'/parameters/{ppm_id}.csv')

    p.export_ply(path+f'/geometry/{ppm_id}.ply')


def main(args):
    
    OUTPUT_PATH = args.output_path
    NUM_TRAIN = args.num_train
    NUM_TEST = args.num_test
    NUM_VAL = args.num_val

    TRAIN_DATA_PATH = OUTPUT_PATH + '/train'
    if not os.path.exists(TRAIN_DATA_PATH):
        os.makedirs(TRAIN_DATA_PATH)
        os.makedirs(TRAIN_DATA_PATH + '/geometry')
        os.makedirs(TRAIN_DATA_PATH + '/parameters')
        os.makedirs(TRAIN_DATA_PATH + '/images')
        os.makedirs(TRAIN_DATA_PATH + '/depth')

    
    if NUM_TEST:
        TEST_DATA_PATH = OUTPUT_PATH + '/test'
        if not os.path.exists(TEST_DATA_PATH):
            os.makedirs(TEST_DATA_PATH)
            os.makedirs(TEST_DATA_PATH + '/geometry')
            os.makedirs(TEST_DATA_PATH + '/parameters')
            os.makedirs(TEST_DATA_PATH + '/images')
            os.makedirs(TEST_DATA_PATH + '/depth')

    if NUM_VAL:
        VAL_DATA_PATH = OUTPUT_PATH + '/val'
        if not os.path.exists(VAL_DATA_PATH):
            os.makedirs(VAL_DATA_PATH)
            os.makedirs(VAL_DATA_PATH + '/geometry')
            os.makedirs(VAL_DATA_PATH + '/parameters')
            os.makedirs(VAL_DATA_PATH + '/images')
            os.makedirs(VAL_DATA_PATH + '/depth')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_path', type=str, required=True, help='Path to dataset')
    parser.add_argument('--num_train', type=int, default=9000, required=True, help='Number of training samples')
    parser.add_argument('--num_test', type=int, default=1000, help='Number of test samples')
    parser.add_argument('--num_val', type=int, required=False, help='Number of validation samples')
    args = parser.parse_args()

    main(args)