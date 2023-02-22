r"""Script to export meshes from PPM parameters."""
import os
import numpy
from pandas import read_csv
from tqdm import tqdm

from src.blender_helpers import Ear

dataset = os.getcwd() + '/dataset100b_meshes'
ppm_labels = read_csv('./resources/PPM_params_all.csv', header=None).values.tolist()

if not os.path.exists(dataset+'/meshes'):
    os.mkdir(dataset + '/meshes')

for file_i in tqdm(os.listdir(dataset + '/ppm_params')):
    ear = Ear()
    ppm_params_without_labels = numpy.load(dataset + '/ppm_params/' + file_i)[10:]
    ppm_params = {ppm_labels[i][0]: ppm_params_without_labels[i]
        for i in range(len(ppm_params_without_labels))}
    ear.set_ppm_params(ppm_params)

    mesh_file = ear.export_mesh()
    os.rename(mesh_file, dataset + '/meshes/' + file_i[:-4] + '.stl')
