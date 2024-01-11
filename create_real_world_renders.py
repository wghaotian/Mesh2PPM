from calendar import c
import os
from uuid import uuid4

import numpy as np
import pandas as pd
import trimesh
import bpy

from create_data import get_camera_position
from bezierppm.render_helpers import render
from bezierppm import BezierPPM


data_dir = 'Real World Data/'
export_path = 'Real World Data/Export/'

ppm_insances = {}
johnny_ppm_instances = {}

for name in os.listdir(f'{data_dir}Raw Meshes'):
    for id in os.listdir(f'{data_dir}Raw Meshes/{name}'):
        ppm_insances[id[:-4]] = [name, 'measured' if 'PC' not in id else 'synthetic']

id_df = pd.DataFrame.from_dict(ppm_insances, orient='index', columns=['name', 'mesh_type'])


for ppm_id, row in id_df.iterrows():
    if row['mesh_type'] == 'synthetic':
        continue

    ppm_to_get = str(ppm_id) + '_target'

    if row['name'] == 'Johnny':
        ppm_to_get += '_KP'

    path_to_mesh = f"{data_dir}Meshes/{ppm_to_get}.ply"

    mesh = trimesh.load(path_to_mesh)
    # open in blender
    # p = BezierPPM()
    # p
    BezierPPM()
    bpy.ops.object.select_all(action='DESELECT')
    bpy.data.objects['Mesh'].select_set(True)
    bpy.ops.object.delete() 
    bpy.ops.import_mesh.ply(filepath=path_to_mesh)

    camera_positions, camera_position_reference = get_camera_position(camera_offset=True, cam_radius=0.2)
    depth_farthest = 0.35
    depth_closest = 0.15


    light = bpy.data.objects['Area']
    light.location = np.array([-0.01, 0.15, 0.1]) * 1000
    light.data.energy = 200000
    # shift light source in global  as done for Parent-Bendy
    light.location[0] += 0.002491701 * 1000
    light.location[1] += 0.066803074 * 1000
    light.location[2] += 0.002296861 * 1000

    os.mkdir(export_path+f'images/{ppm_to_get}')
    os.mkdir(export_path+f'depth/{ppm_to_get}')

    for i in range(camera_positions.shape[1]):
        render(
            resolution=256,
            camera_location=camera_positions[:,i],
            camera_location_reference=camera_position_reference,
            depth_nearest=depth_closest,#0.15
            depth_farthest=depth_farthest,#0.45
            file_path=export_path+f'/images/{ppm_to_get}',
            file_name=f'{i}',
            depth=True
            )
        
        os.rename(export_path+f'/images/{ppm_to_get}/{i}.exr', export_path+f'/depth/{ppm_to_get}/{i}.exr')