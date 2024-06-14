import tempfile
import numpy as np
import cv2
import bpy

from bezierppm import BezierPPM
from .math_helpers import get_quaternion_from_rotation_matrix, compute_rotation_matrix_from_ortho6d
from create_data import get_camera_position

def get_first_ppm_render_from_batch(
      location_parameters,
      rotation_parameters,
      scale_parameters,
      shape_parameters,
      location_target,
      rotation_target,
      scale_target,
      shape_target,
      location_prediction,
      rotation_prediction,
      scale_prediction,
      shape_prediction,
      
    ) -> tuple[np.ndarray, np.ndarray]:

    tempdir = tempfile.TemporaryDirectory().name

    # camera settings
    camera_positions, camera_position_reference = get_camera_position()
    
    target_ppm = {}
    prediction_ppm = {}
    rotation_prediction=get_quaternion_from_rotation_matrix(compute_rotation_matrix_from_ortho6d(rotation_prediction.view(-1,6)[np.newaxis,...]))[0].view(-1)
    
    for i, parameter in enumerate(location_parameters):
        target_ppm[parameter] = location_target[i].item() / 1000
        prediction_ppm[parameter] = location_prediction[i].item() / 1000
        
    for i, parameter in enumerate(rotation_parameters):
        target_ppm[parameter] = rotation_target[i].item()
        prediction_ppm[parameter] = rotation_prediction[i].item()
        
    for i, parameter in enumerate(scale_parameters):
        target_ppm[parameter] = scale_target[i].item()
        prediction_ppm[parameter] = scale_prediction[i].item()
        
    for i, parameter in enumerate(shape_parameters):
        target_ppm[parameter] = shape_target[i].item()
        prediction_ppm[parameter] = shape_prediction[i].item()
        
    ppm = BezierPPM(from_dict=prediction_ppm)

    ppm.render(
        resolution=256,
        file=tempdir+"/img",
        depth=False,
        camera_location=camera_positions[:,12],
        camera_location_reference=camera_position_reference
    )
   
    ppm_img = cv2.imread(tempdir+'/img.png', 0)

    ppm_target = BezierPPM(from_dict=target_ppm)

    ppm_target.render(
        resolution=256,
        file=tempdir+"/img_target",
        depth=False,
        camera_location=camera_positions[:,12],
        camera_location_reference=camera_position_reference
    )
    ppm_img_target = cv2.imread(tempdir+'/img_target.png', 0)


    return ppm_img, ppm_img_target
