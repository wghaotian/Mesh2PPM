import tempfile
import numpy as np
import cv2
import bpy

from bezierppm import BezierPPM
from bezierppm.math_helpers import minimal_distances
from .math_helpers import get_quaternion_from_rotation_matrix, compute_rotation_matrix_from_ortho6d

def map_output_to_ppm_dict(
      prediction:np.ndarray,
      ppm_params_rotation_index:np.ndarray,
      ppm_params_shape_keys_index:np.ndarray,
      ppm_params_scale_index:np.ndarray,
      ppm_params_location_index:np.ndarray,
      ppm_params_labels_full:list[str],
      ) -> dict:

    len_location_parameters = len(ppm_params_location_index)
    len_shape_keys_parameters = len(ppm_params_shape_keys_index)
    len_scale_parameters = len(ppm_params_scale_index)

    # init prediction export with copy of ground truth
    predicition_export = np.array(list(BezierPPM().get_parameter_dict().values()), dtype=np.float32)

    stop = len_location_parameters
    predicition_export[ppm_params_location_index] = 1/1000*prediction[...,:stop]

    start = stop
    stop += len_shape_keys_parameters
    predicition_export[ppm_params_shape_keys_index] = prediction[...,start:stop]

    start = stop
    stop += len_scale_parameters
    predicition_export[ppm_params_scale_index] = prediction[...,start:stop]

    start = stop
    predicition_export[ppm_params_rotation_index] = get_quaternion_from_rotation_matrix(
        compute_rotation_matrix_from_ortho6d(prediction[...,start:].view(-1,6)[np.newaxis,...])
        )[0].view(-1)

    return dict(zip(ppm_params_labels_full, predicition_export))

def get_first_ppm_render_from_batch(
      prediction:np.ndarray,
      ground_truth:np.ndarray,
      ppm_params_rotation:np.ndarray,
      ppm_params_shape_keys:np.ndarray,
      ppm_params_scale:np.ndarray,
      ppm_params_location:np.ndarray,
      ppm_params_labels_full:list[str],
      ppm_params_to_estimate:list[str]
    ) -> np.ndarray:

    ppm_params_rotation_index = [ppm_params_labels_full.index(x) for x in ppm_params_rotation]
    ppm_params_shape_keys_index = [ppm_params_labels_full.index(x) for x in ppm_params_shape_keys]
    ppm_params_scale_index = [ppm_params_labels_full.index(x) for x in ppm_params_scale]
    ppm_params_location_index = [ppm_params_labels_full.index(x) for x in ppm_params_location]

    tempdir = tempfile.TemporaryDirectory().name

    # camera settings
    radius = 0.2
    phi    = np.deg2rad(90)
    theta  = np.deg2rad(0)
    camera_offset = np.array([0.002491701, 0.066803074, 0.002296861])

    x, y, z = radius * np.cos(theta) * np.cos(phi), \
        radius * np.cos(theta) * np.sin(phi), \
        radius * np.sin(theta)#
    camera_location = np.array([x, y, z])

    if ppm_params_to_estimate == 'all':
        camera_location += camera_offset
        camera_location_reference = camera_offset
    else:
        camera_location_reference = np.array([0.0, 0.0, 0.0])

    ppm = BezierPPM(from_dict=map_output_to_ppm_dict(prediction[0],
                                                     ppm_params_rotation_index,
                                                     ppm_params_shape_keys_index,
                                                     ppm_params_scale_index,
                                                     ppm_params_location_index,
                                                     ppm_params_labels_full))

    # light settings
    # set position and energy of light source
    light = bpy.data.objects['Area']
    light.location = np.array([-0.01, 0.15, 0.1]) * 1000
    light.data.energy = 200000

    if ppm_params_to_estimate == 'all':
        # shift light source in global as done for Parent-Bendy
        light.location[0] += camera_offset[0] * 1000
        light.location[1] += camera_offset[1] * 1000
        light.location[2] += camera_offset[2] * 1000    

    ppm.render(
        resolution=256,
        file_path=tempdir,
        file_name='img',
        depth=False,
        camera_location=camera_location,
        camera_location_reference=camera_location_reference
    )
   
    ppm_img = cv2.imread(tempdir+'/img.png', 0)

    ground_truth_export = dict(zip(list(BezierPPM().get_parameter_dict().keys()),
                                   [float(i) for i in list(ground_truth[0])]))
    for parameter in ppm_params_location:
        ground_truth_export[parameter] /= 1000
    ppm_ground_truth = BezierPPM(from_dict=ground_truth_export)

    # light settings
    # set position and energy of light source
    light = bpy.data.objects['Area']
    light.location = np.array([-0.01, 0.15, 0.1]) * 1000
    light.data.energy = 200000

    if ppm_params_to_estimate == 'all':
        # shift light source in global as done for Parent-Bendy
        light.location[0] += camera_offset[0] * 1000
        light.location[1] += camera_offset[1] * 1000
        light.location[2] += camera_offset[2] * 1000

    ppm_ground_truth.render(
        resolution=256,
        file_path=tempdir,
        file_name='img',
        depth=False,
        camera_location=camera_location,
        camera_location_reference=camera_location_reference
    )
    ppm_img_ground_truth = cv2.imread(tempdir+'/img.png', 0)


    return ppm_img, ppm_img_ground_truth
