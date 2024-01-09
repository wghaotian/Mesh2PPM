import os
from uuid import uuid4

import trimesh
import numpy as np
import bpy

from create_data import get_camera_position
from bezierppm.render_helpers import render
from bezierppm import BezierPPM

path_to_mesh = '/Users/felixperfler/Downloads/Meshes/PC10_00826_target.ply'
export_path = '/Users/felixperfler/Downloads/Export/'
ppm_id = str(uuid4())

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

os.mkdir(export_path+f'images/{ppm_id}')
os.mkdir(export_path+f'depth/{ppm_id}')

for i in range(camera_positions.shape[1]):
    render(
        resolution=256,
        camera_location=camera_positions[:,i],
        camera_location_reference=camera_position_reference,
        depth_nearest=depth_closest,#0.15
        depth_farthest=depth_farthest,#0.45
        file_path=export_path+f'/images/{ppm_id}',
        file_name=f'{i}',
        depth=True
        )
    
    os.rename(export_path+f'/images/{ppm_id}/{i}.exr', export_path+f'/depth/{ppm_id}/{i}.exr')