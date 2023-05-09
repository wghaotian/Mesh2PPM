# Usage:
# python run.py -t path/to/input -o out.csv -m model_name -p param_group_name(optional)
#

import argparse
import concurrent.futures
import glob
import os

import numpy as np
import onnxruntime as ort
import onnx
import pandas as pd
from pandas import read_csv
from tqdm import tqdm


class Run:
    def __init__(self, model_path, model_uses_depth, param_group_only=None) -> None:
        self.onnx_sess = ort.InferenceSession(model_path)
        self.model_uses_depth = model_uses_depth
        self.param_group_only = param_group_only

        self.parameter_names = read_csv('resources/PPM_params_default_v1.csv', index_col=0, header=None).index.values
        
        if param_group_only:
            self.param_group_only = True
            self.default_parameters = read_csv('resources/PPM_params_default_v1.csv', index_col=0, header=None).values[:,0].astype(np.float32)
            estimated_parameter_names = read_csv(f'resources/{param_group_only}.csv', index_col=0, header=None).index.values
            self.estimated_parameters_index = np.isin(self.parameter_names, estimated_parameter_names)
        else:
            self.param_group_only = False


    def __call__(self, fpath):

        input_features = np.load(fpath)
        if input_features.dtype == np.uint8:
            input_features = input_features.astype(np.float32) / 255.0
        else:
            input_features = input_features.astype(np.float32)
        
        if self.model_uses_depth:
            input_features_depth = np.load(fpath.replace('/img/img_', '/depth/depth_'))
            if input_features_depth.dtype == np.uint8:
                input_features_depth = input_features_depth.astype(np.float32) / 255.0
            else:
                input_features_depth = input_features_depth.astype(np.float32)

            input_features = np.concatenate((input_features, input_features_depth), axis=0)

        input_features = input_features[np.newaxis, ...]

        model_out = self.onnx_sess.run(None, {'input': input_features})[0][0]

        if self.param_group_only:
            estimated_parameters = self.default_parameters
            
            np.putmask(estimated_parameters,self.estimated_parameters_index,model_out)

            out_dict = dict(zip(self.parameter_names, estimated_parameters))
        else:
            out_dict = dict(zip(self.parameter_names, model_out))

        out_dict['path'] = "/".join(fpath.split('/')[:-2])
        out_dict['id'] = fpath.split('/')[-1][4:-4]

        return out_dict

def main(args):
    
    model_path = os.path.join('onnx_models', f"{args.model_name}.onnx")

    model = onnx.load(model_path)
    
    input_shapes = [[d.dim_value for d in _input.type.tensor_type.shape.dim] for _input in model.graph.input][0]
    if input_shapes[1] == 50:
        model_uses_depth = True
    else:
        model_uses_depth = False


    run = Run(model_path, model_uses_depth=model_uses_depth, param_group_only=args.param_group_only)

    rows = []
    imgs = []
    imgs = glob.glob(os.path.join(args.testset_dir, "*.npy"))

    with concurrent.futures.ThreadPoolExecutor() as executor:
        future_to_url = {executor.submit(run, img): img for img in imgs}
        for future in tqdm(concurrent.futures.as_completed(future_to_url)):
            img = future_to_url[future]
            try:
                data = future.result()
            except Exception as exc:
                print('%r generated an exception: %s' % (img, exc))
            else:
                rows.append(data)            

    df = pd.DataFrame(rows)
    if args.csv_path:
        csv_path = args.csv_path
        # Create the directory if it does not exist
        if not os.path.exists(os.path.dirname(csv_path)):
            try:
                os.makedirs(os.path.dirname(csv_path), exist_ok=True)
                print("Created '%s'" %os.path.dirname(csv_path))
            except OSError:
                print("Directory '%s' cannot be created")
        df.to_csv(csv_path)
    else:
        print(df.describe())

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-t', "--testset_dir", default='.', 
                        help='Path to the dir containing input data in .npy or .png to be evaluated')
    parser.add_argument('-o', "--csv_path", default=None, help='Dir to the csv that saves the results')
    parser.add_argument('-m', "--model_name", default=None, help='Name of the model')
    parser.add_argument('-p', "--param_group_only", default=None, help='Name of the parameter group to be evaluated')
    
    args = parser.parse_args()

    main(args)