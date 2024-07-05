import tempfile
import argparse
import os
import torch
import numpy as np
import cv2
os.environ["OPENCV_IO_ENABLE_OPENEXR"]="1"
import trimesh
import csv
import yaml
import pandas as pd
import bpy
from bezierppm import BezierPPM
from bezierppm.render_helpers import render
from bezierppm.math_helpers import minimal_distances

from src.swin_transformer_v2 import SwinTransformerV2
from src.math_helpers import get_quaternion_from_rotation_matrix, compute_rotation_matrix_from_ortho6d
from create_data import get_camera_position

def get_model_input(path_to_mesh, views, depth) -> np.ndarray:
    camera_positions, camera_position_reference = get_camera_position(cam_radius=0.2)

    BezierPPM().points
    bpy.ops.object.select_all(action='DESELECT')
    bpy.data.objects['Mesh'].select_set(True)
    bpy.ops.object.delete()
    if path_to_mesh:
        bpy.ops.import_mesh.stl(filepath=path_to_mesh)
    else:
        BezierPPM().points
        
    tempdir = tempfile.TemporaryDirectory().name
    data = []
    depth_data = []

    if views == 1:
        views_list = [12]
    elif views == 3:
        views_list = [2, 12, 23]
    elif views == 9:
        views_list = [0, 2, 4, 10, 12, 14, 20, 22, 24]
    elif views == 25:
        views_list = list(range(25))

    for i in range(camera_positions.shape[1]):

        if i in views_list:
            render(
                dirpath=tempdir,
                filename="img",
                camera_location=camera_positions[:,i],
                camera_location_reference=camera_position_reference,
                light_shape='SQUARE',
                light_power=350000,
                # light_power=200000,
                light_location=[-0.01*1000, 0.15*1000, 0.1*1000],
                depth=depth
            )

            data.append(cv2.imread(tempdir+'/img.png', 0))
            if depth:
                depth_data.append(cv2.imread(tempdir+'/img.exr', 0))
        
    
    if depth:
        for i in depth_data:
            data.append(i)
        return np.stack(data).astype(np.float32) / 255.0
    else:
        return np.stack(data).astype(np.float32) / 255.0

     

def get_model_prediction(model, data):
    all_parameters = []
    with open(f'./configurations/PPM Parameters.csv', mode ='r') as file:
        csvFile = csv.reader(file)
        for lines in csvFile:
            all_parameters.append(lines[0])

    location_parameters = [param for param in all_parameters if 'Location' in param and 'Parent' not in param]
    rotation_parameters = [param for param in all_parameters if 'Rotation' in param and 'Parent' not in param]
    scale_parameters = [param for param in all_parameters if 'Scale' in param and 'Parent' not in param]
    shape_parameters = [param for param in all_parameters if 'Shape' in param]

    with torch.no_grad():
        out = model(torch.tensor(data).unsqueeze(0))

        location_prediction=out[:,:len(location_parameters)][0].detach().cpu()
        rotation_prediction=out[:, len(location_parameters)+len(scale_parameters)+len(shape_parameters):][0].detach().cpu()
        scale_prediction=out[:, len(location_parameters):len(location_parameters)+len(scale_parameters)][0].detach().cpu()
        shape_prediction=out[:, len(location_parameters)+len(scale_parameters):len(location_parameters)+len(scale_parameters)+len(shape_parameters)][0].detach().cpu()

        prediction_ppm = {}
        rotation_prediction=get_quaternion_from_rotation_matrix(compute_rotation_matrix_from_ortho6d(rotation_prediction.view(-1,6)[np.newaxis,...]))[0].view(-1)
        
        for i, parameter in enumerate(location_parameters):
            prediction_ppm[parameter] = location_prediction[i].item() / 1000
            
        for i, parameter in enumerate(rotation_parameters):
            prediction_ppm[parameter] = rotation_prediction[i].item()
            
        for i, parameter in enumerate(scale_parameters):
            prediction_ppm[parameter] = scale_prediction[i].item()
            
        for i, parameter in enumerate(shape_parameters):
            prediction_ppm[parameter] = shape_prediction[i].item()
        
        return prediction_ppm

def main(args):
    with open(args.configuration, 'r') as file:
        CONFIGURATION = yaml.safe_load(file)

    model = SwinTransformerV2(
                    img_size=CONFIGURATION['model']['img_size'],
                    in_chans=2*CONFIGURATION['model']['number_of_camera_views'] if CONFIGURATION['model']['depth'] else CONFIGURATION['model']['number_of_camera_views'],
                    num_classes=188,
                    window_size=CONFIGURATION['model']['window_size'],
                    depths=CONFIGURATION['model']['depths'],
                    num_heads=CONFIGURATION['model']['num_heads'],
                    weights = torch.ones(4)
                )

    model.load_state_dict(torch.load(args.model_checkpoint, map_location=torch.device('cpu'))["model_state_dict"])
    model.eval()

    prediciton_df = []

    for stl_file in os.listdir(args.stl_dir):
        if stl_file[-4:] != ".stl":
            continue
        print(f"{args.stl_dir}/{stl_file}")

        data = get_model_input(path_to_mesh=f"{args.stl_dir}/{stl_file}", views=CONFIGURATION['model']['number_of_camera_views'], depth=CONFIGURATION['model']['depth'])
        target_cloud = np.array(trimesh.load_mesh(f"{args.stl_dir}/{stl_file}").vertices)

        prediction_ppm = get_model_prediction(model, data)

        if not os.path.exists(f"{args.stl_dir}/Prediction Local STL/"): 
            os.makedirs(f"{args.stl_dir}/Prediction Local STL/") 
        BezierPPM(from_dict=prediction_ppm).export_stl(file=f"{args.stl_dir}/Prediction Local STL/{stl_file[:-4]}.stl")
        
        if not os.path.exists(f"{args.stl_dir}/Prediction Local Blender/"): 
            os.makedirs(f"{args.stl_dir}/Prediction Local Blender") 
        BezierPPM(from_dict=prediction_ppm).export_blend(file=f"{args.stl_dir}/Prediction Local Blender/{stl_file[:-4]}.blend")
        
        predicted_cloud = np.array(trimesh.load_mesh(f"{args.stl_dir}/Prediction Local STL/{stl_file[:-4]}.stl").vertices)

        minimal_distances_direction_1 = minimal_distances(predicted_cloud, target_cloud)
        minimal_distances_direction_2 = minimal_distances(target_cloud, predicted_cloud)

        if predicted_cloud.shape[0] == target_cloud.shape[0]:
            distances = np.sqrt(np.sum((predicted_cloud-target_cloud)**2, axis=1))
        else:
            distances = minimal_distances_direction_1

        prediciton_df.append(
            {
                "File Path": f"{args.stl_dir}/{stl_file}",
                "RMSE": np.sqrt(np.mean(distances**2)),
                "Completeness 1mm": np.sum(distances < 1) / distances.shape[0],
                "Completeness 2mm": np.sum(distances < 2) / distances.shape[0],
                "Hausdorff Distance": np.max([np.max(distances), np.max(distances)]),
                "Chamfer Distance": np.mean(minimal_distances_direction_1) + np.mean(minimal_distances_direction_2)
            }
        )

    pd.DataFrame(prediciton_df).to_csv(f"{args.stl_dir}/results.csv")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--configuration', required=True, help='Path to configuration file.')
    parser.add_argument('--stl_dir', required=True, help='Path to directory containg the stl files.')
    parser.add_argument('--model_checkpoint', required=True, help='Path to model checkpoint file.')
    
    args = parser.parse_args()

    main(args)