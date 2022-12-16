import sys
import bpy 
import torch
import os
import uuid
from contextlib import redirect_stdout
import io
import cv2
from torchvision import transforms
import matplotlib.pyplot as plt
import shutil
import mathutils
import math
import sys
import cv2
os.environ["OPENCV_IO_ENABLE_OPENEXR"]="1"
import numpy as np
from pyntcloud import PyntCloud

class Bone():

    def __init__(self, name, ear):

        self.name = name
        ear.bones.append(self)
        ear.bonesLookup[self.name] = self

    def rotation(self, point, axis, val):

        if axis == 'W':
            axis_idx = 0
        elif axis == 'X':
            axis_idx = 1
        elif axis == 'Y':
            axis_idx = 2
        elif axis == 'Z':
            axis_idx = 3
        else:
            axis_idx = "error"

        bpy.data.objects["Armature"].pose.bones[self.name + "-" + point].rotation_quaternion[axis_idx] = float(val)

    def location(self, point, axis, val):

        if axis == 'X':
            axis_idx = 0
        elif axis == 'Y':
            axis_idx = 1
        elif axis == 'Z':
            axis_idx = 2
        else:
            axis_idx = "error"

        bpy.data.objects["Armature"].pose.bones[self.name + "-" + point].location[axis_idx] = float(val)

    def scaling(self, point, axis, val):

        if axis == 'X':
            axis_idx = 0
        elif axis == 'Y':
            axis_idx = 1
        elif axis == 'Z':
            axis_idx = 2
        else:
            axis_idx = "error"

        bpy.data.objects["Armature"].pose.bones[self.name + "-" + point].scale[axis_idx] = float(val)


class Ear:

    def __init__(self, name="Ear") -> None:

        self.blender_tmp_dir = os.path.join(os.getcwd() + '/resources/tmp_' + str(uuid.uuid4()))
        if not os.path.exists(self.blender_tmp_dir):
            os.makedirs(self.blender_tmp_dir)

        

        self.logfile = self.blender_tmp_dir + '/blender_render.log'
        open(self.logfile, 'a').close()
        self.old = os.dup(sys.stdout.fileno())
        sys.stdout.flush()
        os.close(sys.stdout.fileno())
        self.fd = os.open(self.logfile, os.O_WRONLY)

        # load standard ear
        bpy.ops.wm.open_mainfile(filepath='./resources/PPM_modified_v1.blend')


        # disable output redirection
        os.close(self.fd)
        os.dup(self.old)
        os.close(self.old)

        self.name = name
        self.bones = []
        self.bonesLookup = {}


        Bone("Lobulus", self)
        Bone("Helix_low", self)
        Bone("Helix_middle", self)
        Bone("Helix_up", self)
        Bone("Tragus", self)
        Bone("Antitragus", self)
        Bone("Antihelix", self)
        Bone("Crus_inferius_anthelicis", self)
        Bone("Crus_superius_anthelicis", self)
        Bone("Size", self)
    
    def __del__(self):

        shutil.rmtree(self.blender_tmp_dir)

    def select(self, label, action):
        if action:
            bpy.ops.object.select_all(action='DESELECT')
            for obj in bpy.data.objects:
                obj.hide_render = True
            bpy.data.objects[label].hide_render = False
            bpy.data.objects["Area"].hide_render = False
            bpy.data.objects["Armature"].hide_render = False
            bpy.data.objects[label].select_set(True)
            bpy.context.view_layer.objects.active = bpy.data.objects[label]
        else:
            bpy.data.objects[label].select_set(False)
            bpy.ops.object.select_all(action='DESELECT')

    def __shapeKey(self, name: str, val: float):
        bpy.data.shape_keys["Key.002"].key_blocks[name].value = val

    def modifiers(self, state: bool):
        """Enable or disable modifiers"""

        bpy.data.objects["ARI_PPM_v1"].modifiers["DataTransfer"].show_render = state
        bpy.data.objects["ARI_PPM_v1"].modifiers["DataTransfer"].show_viewport = state
        bpy.data.objects["ARI_PPM_v1"].modifiers["DataTransfer"].show_in_editmode = state
        bpy.data.objects["ARI_PPM_v1"].modifiers["DataTransfer"].show_on_cage = state
        bpy.data.objects["ARI_PPM_v1"].modifiers["Decimate"].show_render = state
        bpy.data.objects["ARI_PPM_v1"].modifiers["Decimate"].show_viewport = state

    def get_pc(self) -> np.ndarray:
        """Get point cloud from blender"""

        # get the updated mesh data
        # self.select('Armature', True)
        # bpy.ops.object.mode_set(mode='POSE')
        # self.select('Armature', False)
        # self.select('ARI_PPM_v1', True)
        # put object in edit mode
        # bpy.ops.object.posemode_toggle()



        # mesh = bpy.data.objects["ARI_PPM_v1"].data
        # bm = bmesh.new()
        # bm.from_mesh(mesh)
        # bmesh.ops.triangulate(bm, faces=bm.faces)
        # bpy.ops.object.mode_set(mode='OBJECT')
        # bm.to_mesh(mesh)
        # bm.free()

        # # get the vertices
        # vertices = [v.co for v in mesh.vertices]
        # self.select('Armature', False)


        # # return vertices
        # return np.array(vertices)

        cloud = PyntCloud.from_file(self.export_pc())
        cloud = cloud.points.values


        return cloud.astype(np.float32)

    def export_pc(self):
        """Export point cloud from blender"""

        target_file_ply = self.blender_tmp_dir + f'/pc_{str(uuid.uuid4())}.ply'
        self.select('ARI_PPM_v1', True)
        with redirect_stdout(io.StringIO()):
            bpy.ops.export_mesh.ply(filepath=target_file_ply, use_selection=True, use_normals=False, use_uv_coords=False, use_colors=False)
        self.select('ARI_PPM_v1', False)

        return target_file_ply

    def export_mesh(self):
        """Export mesh from blender"""
        
        target_file_stl = self.blender_tmp_dir + f'/mesh_{str(uuid.uuid4())}.stl'
        self.select('ARI_PPM_v1', True)
        with redirect_stdout(io.StringIO()):
            bpy.ops.export_mesh.stl(filepath=target_file_stl, use_selection=True, use_scene_unit=True)
        self.select('ARI_PPM_v1', False)

        return target_file_stl
    
    def get_image(self, path_to_img, img_size=256):

        # read in using cv2
        img = cv2.imread(path_to_img, 0)

        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
        img = cv2.resize(img, (img_size, img_size))
        transform = transforms.Compose([
                        transforms.ToTensor()
                    ])
        img = transform(img).to(torch.float32)

        return img

    def get_depth(self, path_to_depth, img_size=256):

        depth = cv2.imread(path_to_depth, cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
        
        # Convert to 8-bit and grayscale
        depth = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        depth = cv2.resize(depth, (img_size, img_size))
        depth = cv2.cvtColor(depth, cv2.COLOR_BGR2GRAY)
        transform = transforms.Compose([
                        transforms.ToTensor()
                    ])
        depth = transform(depth).to(torch.float32)

        return depth
    
    def plot_pc(self):
            
            pt = self.get_pc()
    
            fig = plt.figure()
            ax = fig.add_subplot(111, projection='3d')
            ax.scatter([p[0] for p in pt], [p[1] for p in pt], [p[2] for p in pt])
            ax.set_xlabel('X Label')
            ax.set_ylabel('Y Label')
            ax.set_zlabel('Z Label')
            plt.show()


    def rotate(self, bone_name:str, point: str, rotation:tuple=(0,0,0,0)):
        """Rotate bone"""
        self.bonesLookup[bone_name].rotation(point, 'W', rotation[0])
        self.bonesLookup[bone_name].rotation(point, 'X', rotation[1])
        self.bonesLookup[bone_name].rotation(point, 'Y', rotation[2])
        self.bonesLookup[bone_name].rotation(point, 'Z', rotation[3])

    def translate(self, bone_name:str, point: str, location:tuple=(0,0,0)):
        """Translate bone"""
        self.bonesLookup[bone_name].location(point, 'X', location[0])
        self.bonesLookup[bone_name].location(point, 'Y', location[1])
        self.bonesLookup[bone_name].location(point, 'Z', location[2])
    
    def scale(self, bone_name:str, point: str, scale:tuple=(0,0,0)):
        """Scale bone"""
        self.bonesLookup[bone_name].scaling(scale)

    
    def transform_shape_key(self, shape_key_name:str, value:float):
        """Transform shape key"""
        self.__shapeKey(shape_key_name, value)

    def set_ppm_params(self, params:dict):
        """Set PPM parameters"""
        for line, value in params.items():
            transform = line.split('_')[0]
            line = '_'.join(line.split('_')[1:])

            if transform == "Rotation":
                self.bonesLookup[line.split('-')[0]].rotation(line.split('-')[1].split('_')[0], line.split('_')[-1], value)
            elif transform == "Location":
                self.bonesLookup[line.split('-')[0]].location(line.split('-')[1].split('_')[0], line.split('_')[-1], value)
            elif transform == "Scale":
                if 'Size-Bendy' in line:
                    self.bonesLookup[line.split('-')[0]].scaling(line.split('-')[1].split('_')[0], line.split('_')[-1], value)
                else:
                    self.bonesLookup[line.split('-')[0]].scaling(line.split('-')[1].split('_')[0], 'X', value)
                    self.bonesLookup[line.split('-')[0]].scaling(line.split('-')[1].split('_')[0], 'Y', value)
                    self.bonesLookup[line.split('-')[0]].scaling(line.split('-')[1].split('_')[0], 'Z', value)

            elif transform == "Shape":
                self.__shapeKey('_'.join(line.split('_')[1:]), value)

    def render(self, arg_res: int, arg_depth: bool=True, arg_shade_smooth: bool=True, arg_image_comp: int=0, arg_image_col_dep='8', cam_loc:tuple=(-10,200,5), cam_rot:tuple=(90, 0, 180), cam_loc_ref:tuple=None, arg_depth_farthest=0,arg_depth_nearest='cam_loc', arg_depth_codec_exr='NONE', arg_depth_col_dep_exr='16', arg_depth_comp_exr=8) -> tuple:
        """Render image from blender"""
        render_id = f'{str(uuid.uuid4())}'

        # Scene-render settings
        bpy.context.scene.render.engine = 'CYCLES' # CYCLES, BLENDER_EEVEE, WORKBENCH
        bpy.context.view_layer.cycles.denoising_store_passes = True

        cam = bpy.data.objects['Camera']
        cam.rotation_mode = 'XYZ'
        bpy.context.scene.camera = cam  

        # Optionally smooth mesh faces for more pleasing rendering results
        if arg_shade_smooth:
            mesh = bpy.context.object.data
            for f in mesh.polygons:
                f.use_smooth = True

        cam.location = mathutils.Vector((float(cam_loc[0]),
                                            float(cam_loc[1]),
                                            float(cam_loc[2])))
        bpy.context.view_layer.update()

        cam.rotation_euler = mathutils.Euler((math.radians(float(cam_rot[0])),
                                                    math.radians(float(cam_rot[1])),
                                                    math.radians(float(cam_rot[2]))), cam.rotation_mode)

        if cam_loc_ref is not None:

            cam_loc_mtx = cam.matrix_world.to_translation()
            cam_rot = mathutils.Vector((float(cam_loc_ref[0]),
                                        float(cam_loc_ref[1]),
                                        float(cam_loc_ref[2]))) - cam_loc_mtx

            cam_rot_quat = cam_rot.to_track_quat('-Z','Y')

            cam.rotation_euler = cam_rot_quat.to_euler()

        bpy.context.view_layer.update()

        # render image and depth information, and store as png and exr files

        bpy.context.scene.render.use_compositing = True
        bpy.context.scene.render.filepath = self.blender_tmp_dir + f'/img_{render_id}'
        
        bpy.data.scenes["Scene"].render.resolution_x = arg_res
        bpy.data.scenes["Scene"].render.resolution_y = arg_res
        bpy.data.scenes["Scene"].render.image_settings.color_depth = arg_image_col_dep
        bpy.data.scenes["Scene"].render.image_settings.compression = arg_image_comp
        bpy.data.scenes["Scene"].render.image_settings.color_mode = 'BW'
        
        # Enable nodes
        bpy.context.scene.use_nodes = True

        tree = bpy.context.scene.node_tree
        links = tree.links

        # Clear default nodes
        for n in tree.nodes:
            tree.nodes.remove(n)

        # Create render-layers node
        render_layer = tree.nodes.new(type='CompositorNodeRLayers')

        # Create denoising node
        denoise = tree.nodes.new(type='CompositorNodeDenoise')

        if arg_depth:
            # Create map-range node
            map = tree.nodes.new(type='CompositorNodeMapRange')
                            
            if arg_depth_farthest=='0': #default
                map.inputs[1].default_value = 0 # map minimum in Blender units
            else:
                map.inputs[1].default_value = float(arg_depth_farthest) # map minimum in Blender units

            if arg_depth_nearest=='cam_loc': # default
                # Set map maximum to Euclidian distance of camera to origin
                cam = bpy.data.objects['Camera']
                dist_l2 = math.sqrt(cam.location.x**2 + cam.location.y**2 + cam.location.z**2)
                map.inputs[2].default_value = dist_l2 # map maximum in Blender units
            else:
                map.inputs[2].default_value = float(arg_depth_nearest) # map maximum in Blender units

            # Map values between 1 (white) and zero (black)
            map.inputs[3].default_value = 1 # map minimum in normalised units (linear steps when using OPEN_EXR)
            map.inputs[4].default_value = 0 # map minimum in normalised units (linear steps when using OPEN_EXR)

            # Link output of render-layers node to input of map node (exr depth)
            links.new(render_layer.outputs['Depth'], map.inputs['Value'])

            # Create a file-output node, set the path, and file format (exr depth)
            fileOutput_exr_depth = tree.nodes.new(type='CompositorNodeOutputFile')
            fileOutput_exr_depth.base_path = self.blender_tmp_dir
            fileOutput_exr_depth.format.file_format = "OPEN_EXR"
            fileOutput_exr_depth.file_slots[0].path = f"depth_{render_id}." + fileOutput_exr_depth.format.file_format # file name with appended frame idx
            fileOutput_exr_depth.format.color_depth = arg_depth_col_dep_exr
            fileOutput_exr_depth.format.compression = arg_depth_comp_exr
            fileOutput_exr_depth.format.exr_codec = arg_depth_codec_exr # [‘NONE’, ‘PXR24’, ‘ZIP’, ‘PIZ’, ‘RLE’, ‘ZIPS’, ‘B44’, ‘B44A’, ‘DWAA’, ‘DWAB’], default ‘NONE’

            # Link output of map node to input of compositor-output node (exr depth)
            links.new(map.outputs['Value'], fileOutput_exr_depth.inputs['Image'])

            # # Create a file-output node, set the path, and file format (png depth)
            # fileOutput_png_depth = tree.nodes.new(type='CompositorNodeOutputFile')
            # fileOutput_png_depth.base_path = os.path.join(self.path,'img_depth','png')
            # fileOutput_png_depth.format.file_format = "PNG"
            # fileOutput_png_depth.file_slots[0].path = f"depth_{render_id}." + fileOutput_png_depth.format.file_format # file name with appended frame idx
            # fileOutput_png_depth.format.color_depth = arg_depth_col_dep_png
            # fileOutput_png_depth.format.compression = int(arg_depth_comp_png)

            # # Link output of map node to input of compositor-output node (png depth)
            # links.new(map.outputs['Value'], fileOutput_png_depth.inputs['Image'])

            # Link noisy-image / denoising-normal / denoising-albedo outputs render-layer node 
            # with input of denoising node (png)
        links.new(render_layer.outputs['Image'], denoise.inputs['Image'])
        links.new(render_layer.outputs['Denoising Normal'], denoise.inputs['Normal'])
        links.new(render_layer.outputs['Denoising Albedo'], denoise.inputs['Albedo'])

        # Create a file-output node, set the path, and file format (png)
        fileOutput_png = tree.nodes.new(type='CompositorNodeOutputFile')
        fileOutput_png.base_path = self.blender_tmp_dir
        fileOutput_png.format.file_format = "PNG"
        fileOutput_png.file_slots[0].path = f'/img_{render_id}'
        fileOutput_png.format.color_depth = arg_image_col_dep
        fileOutput_png.format.compression = int(arg_image_comp)

        # Link denoise-node output with compositor-output node (png)
        links.new(denoise.outputs['Image'], fileOutput_png.inputs['Image'])



        self.old = os.dup(sys.stdout.fileno())
        sys.stdout.flush()
        os.close(sys.stdout.fileno())
        self.fd = os.open(self.logfile, os.O_WRONLY)


        # Render!
        bpy.ops.render.render()


        # disable output redirection
        os.close(self.fd)
        os.dup(self.old)
        os.close(self.old)

        
        # os.remove(self.blender_tmp_dir + f'/img_{render_id}.png')

        # rename current files by removing automatically appended frame index
        if arg_depth:
            os.rename(self.blender_tmp_dir + f'/depth_{render_id}.OPEN_EXR0000.exr', self.blender_tmp_dir + f'/depth_{render_id}.exr')

        os.rename(self.blender_tmp_dir + f'/img_{render_id}0000.png', 
            self.blender_tmp_dir + f'/img_{render_id}.png')

        bpy.context.scene.render.use_compositing = False

        if arg_depth:
            return self.blender_tmp_dir + f'/img_{render_id}.png', self.blender_tmp_dir + f'/depth_{render_id}.exr'
        else:
            return self.blender_tmp_dir + f'/img_{render_id}.png', None

if __name__ == "__main__":
    ear = Ear()

    import time

    times = []
    for i in range(25):
        start = time.time()
        # img, depth = ear.render(arg_depth=True, arg_res=256)
        pt1=ear.get_pc()


        ear.translate('Lobulus', 'End', (1,1,1))
        ear.rotate('Lobulus', 'Start', (1,1,1,1))
        ear.transform_shape_key('Upper_helix-Depth', 0.3)

        # ear.render(arg_depth=True, arg_res=256)
        pt2=ear.get_pc()
        img = ear.get_image(img)
        depth = ear.get_depth(depth)
        # ear.export_mesh()
        end = time.time()
        times.append(round(end - start, 2))

    print(f"Total render time: {round(sum(times), 2)}s")
    print(f"Average render time: {round(sum(times)/len(times), 2)}s")


    times = []
    for i in range(25):
        start = time.time()
        img, depth = ear.render(arg_depth=False, arg_res=256)
        img = ear.get_image(img)
        end = time.time()
        times.append(round(end - start, 2))

    print(f"Total render time: {sum(times)}s")
    print(f"Average render time: {round(sum(times)/len(times), 2)}s")
