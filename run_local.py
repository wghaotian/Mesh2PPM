# Usage:
# python run_local.py -t path/to/input -o out.csv
#

import argparse
import concurrent.futures
import glob
import os

import numpy as np
import numpy.polynomial.polynomial as poly
import onnxruntime as ort
import onnx
import pandas as pd
from tqdm import tqdm


class Run:
    def __init__(self, model_path, model_uses_depth) -> None:
        self.onnx_sess = ort.InferenceSession(model_path)
        self.model_uses_depth = model_uses_depth

    def __call__(self, fpath):

        if self.model_uses_depth:
            input_features = np.load(fpath)
            input_features_depth = np.load(fpath.replace('/img/img_', '/depth/depth_'))

            input_features = np.concatenate((input_features, input_features_depth), axis=0)


        model_out = self.onnx_sess.run(None, {'input': input_features.astype('float32')[np.newaxis, ...]})[0][0]

        return {
            'path': "/".join(fpath.split('/')[:-2]),
            'id': fpath.split('/')[-1][4:-4],
            'output': model_out
            }

def main(args):
    
    model_path = os.path.join('onnx_models', 'model.onnx')

    model = onnx.load(model_path)
    
    input_shapes = [[d.dim_value for d in _input.type.tensor_type.shape.dim] for _input in model.graph.input][0]
    if input_shapes[1] == 50:
        model_uses_depth = True
    else:
        model_uses_depth = False


    run = Run(model_path, model_uses_depth=model_uses_depth)

    rows = []
    imgs = []
    imgs = glob.glob(os.path.join(args.testset_dir, "*.npy"))

    with concurrent.futures.ThreadPoolExecutor() as executor:
        future_to_url = {executor.submit(run, img): img for img in imgs}
        for future in tqdm(concurrent.futures.as_completed(future_to_url)):
            clip = future_to_url[future]
            try:
                data = future.result()
            except Exception as exc:
                print('%r generated an exception: %s' % (clip, exc))
            else:
                rows.append(data)            

    df = pd.DataFrame(rows)
    if args.csv_path:
        csv_path = args.csv_path
        df.to_csv(csv_path)
    else:
        print(df.describe())

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-t', "--testset_dir", default='.', 
                        help='Path to the dir containing input data in .npy or .png to be evaluated')
    parser.add_argument('-o', "--csv_path", default=None, help='Dir to the csv that saves the results')
    
    args = parser.parse_args()

    main(args)