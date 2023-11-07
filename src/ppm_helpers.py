import numpy as np
import tempfile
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
      transform_rotation_parameters=True,
      ) -> list[dict]:


    len_rotation_parameters = (len(ppm_params_rotation_index)//4)*6 if ppm_params_rotation_index is not None else 0
    len_shape_keys_parameters = len(ppm_params_shape_keys_index) if ppm_params_shape_keys_index is not None else 0
    len_scale_parameters = len(ppm_params_scale_index) if ppm_params_scale_index is not None else 0
    len_location_parameters = len(ppm_params_location_index) if ppm_params_location_index is not None else 0

    # init prediction export with copy of ground truth
    predicition_export = np.array(list(BezierPPM().get_parameter_dict().values()), dtype=np.float32)

    if len_location_parameters > 0:
        predicition_export[ppm_params_location_index] = 1/1000*prediction[...,:len_location_parameters]
    if len_shape_keys_parameters > 0:
        predicition_export[ppm_params_shape_keys_index] = prediction[...,len_location_parameters:len_location_parameters+len_shape_keys_parameters]
    if len_scale_parameters > 0:
        predicition_export[ppm_params_scale_index] = prediction[...,len_location_parameters+len_shape_keys_parameters:len_location_parameters+len_shape_keys_parameters+len_scale_parameters]
    if len_rotation_parameters > 0:
        if transform_rotation_parameters:
            predicition_export[ppm_params_rotation_index] = get_quaternion_from_rotation_matrix(
                compute_rotation_matrix_from_ortho6d(prediction[...,
                        len_location_parameters+len_shape_keys_parameters+len_scale_parameters:]\
                    .view(-1,6)[np.newaxis,...])
            )[0].view(-1)
        else:
            predicition_export[ppm_params_rotation_index] = prediction[...,
                       len_location_parameters+len_shape_keys_parameters+len_scale_parameters:]

    return dict(zip(ppm_params_labels_full, predicition_export))

def get_minimal_distances_for_batch(
      prediction:np.ndarray,
      ground_truth:np.ndarray,
      ppm_params_rotation:np.ndarray,
      ppm_params_shape_keys:np.ndarray,
      ppm_params_scale:np.ndarray,
      ppm_params_location:np.ndarray,
      ppm_params_labels_full:list[str]
    ) -> np.ndarray:

    ppm_params_rotation_index = [ppm_params_labels_full.index(x) for x in ppm_params_rotation] if ppm_params_rotation is not None else None
    ppm_params_shape_keys_index = [ppm_params_labels_full.index(x) for x in ppm_params_shape_keys] if ppm_params_shape_keys is not None else None
    ppm_params_scale_index = [ppm_params_labels_full.index(x) for x in ppm_params_scale] if ppm_params_scale is not None else None
    ppm_params_location_index = [ppm_params_labels_full.index(x) for x in ppm_params_location] if ppm_params_location is not None else None

    min_distance = 0
    max_distance = 0
    mean_distance = 0
    median_distance = 0
    for i in range(prediction.shape[0]):

        ppm = BezierPPM(from_dict=map_output_to_ppm_dict(prediction[i], ppm_params_rotation_index, ppm_params_shape_keys_index, ppm_params_scale_index, ppm_params_location_index, ppm_params_labels_full))
        ppm_target = BezierPPM(from_dict=dict(zip(ppm_params_labels_full, np.array(ground_truth[i]))))

        distances = minimal_distances(ppm, ppm_target)
        min_distance += distances.min()
        max_distance += distances.max()
        mean_distance += distances.mean()
        median_distance += np.median(distances)


    return min_distance/len(prediction), max_distance/len(prediction), mean_distance/len(prediction), median_distance/len(prediction)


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

    ppm_params_rotation_index = [ppm_params_labels_full.index(x) for x in ppm_params_rotation] if ppm_params_rotation is not None else None
    ppm_params_shape_keys_index = [ppm_params_labels_full.index(x) for x in ppm_params_shape_keys] if ppm_params_shape_keys is not None else None
    ppm_params_scale_index = [ppm_params_labels_full.index(x) for x in ppm_params_scale] if ppm_params_scale is not None else None
    ppm_params_location_index = [ppm_params_labels_full.index(x) for x in ppm_params_location] if ppm_params_location is not None else None

    tempdir = tempfile.TemporaryDirectory().name

    # camera settings
    radius = 0.3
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

    ppm = BezierPPM(from_dict=map_output_to_ppm_dict(prediction[0], ppm_params_rotation_index, ppm_params_shape_keys_index, ppm_params_scale_index, ppm_params_location_index, ppm_params_labels_full))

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

    ground_truth_export = dict(zip(list(BezierPPM().get_parameter_dict().keys()), [float(i) for i in list(ground_truth[0])]))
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
