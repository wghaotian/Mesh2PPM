import argparse
import os

import numpy as np
import pandas as pd
import trimesh

from bezierppm.math_helpers import minimal_distances

def main(args):

    prediciton_df = []
    prediciton_manual_df = []

    for stl_file in os.listdir(args.stl_dir):
        if stl_file[-4:] != ".stl":
            continue
        print(f"{args.stl_dir}/{stl_file}")

        target_cloud = np.array(trimesh.load_mesh(f"{args.stl_dir}/Original STL/{stl_file}").vertices)
        predicted_cloud = np.array(trimesh.load_mesh(f"{args.stl_dir}/Manual STL/{stl_file}").vertices)
        predicted_lala = np.array(trimesh.load_mesh(f"{args.stl_dir}/Prediction STL/{stl_file}").vertices)

        minimal_distances_direction_1 = minimal_distances(predicted_cloud, target_cloud)
        minimal_distances_direction_2 = minimal_distances(target_cloud, predicted_cloud)

        if predicted_cloud.shape[0] == target_cloud.shape[0]:
            distances = np.sqrt(np.sum((predicted_cloud-target_cloud)**2, axis=1))
        else:
            distances = minimal_distances_direction_1

        print("Manuel")
        print(
            " RMSE", np.sqrt(np.mean(distances**2)), "\n",
            "Completeness 1mm", np.sum(distances < 1) / distances.shape[0], "\n",
            "Hausdorff Distance", np.max([np.max(distances), np.max(distances)]), "\n",
            "Chamfer Distance", np.mean(minimal_distances_direction_1) + np.mean(minimal_distances_direction_2)
        )
        prediciton_manual_df.append(
            {
                "File Path": f"{args.stl_dir}/Manual STL/{stl_file}",
                "RMSE": np.sqrt(np.mean(distances**2)),
                "Completeness 1mm": np.sum(distances < 1) / distances.shape[0],
                "Completeness 2mm": np.sum(distances < 2) / distances.shape[0],
                "Hausdorff Distance": np.max([np.max(distances), np.max(distances)]),
                "Chamfer Distance": np.mean(minimal_distances_direction_1) + np.mean(minimal_distances_direction_2)
            }
        )

        minimal_distances_direction_1 = minimal_distances(predicted_lala, target_cloud)
        minimal_distances_direction_2 = minimal_distances(target_cloud, predicted_lala)

        if predicted_lala.shape[0] == target_cloud.shape[0]:
            distances = np.sqrt(np.sum((predicted_lala-target_cloud)**2, axis=1))
        else:
            distances = minimal_distances_direction_1

        print("Geschweinert")
        print(
            " RMSE", np.sqrt(np.mean(distances**2)), "\n",
            "Completeness 1mm", np.sum(distances < 1) / distances.shape[0], "\n",
            "Hausdorff Distance", np.max([np.max(distances), np.max(distances)]), "\n",
            "Chamfer Distance", np.mean(minimal_distances_direction_1) + np.mean(minimal_distances_direction_2)
        )
        prediciton_df.append(
            {
                "File Path": f"{args.stl_dir}/Prediction STL/{stl_file}",
                "RMSE": np.sqrt(np.mean(distances**2)),
                "Completeness 1mm": np.sum(distances < 1) / distances.shape[0],
                "Completeness 2mm": np.sum(distances < 2) / distances.shape[0],
                "Hausdorff Distance": np.max([np.max(distances), np.max(distances)]),
                "Chamfer Distance": np.mean(minimal_distances_direction_1) + np.mean(minimal_distances_direction_2)
            }
        )

    pd.DataFrame(prediciton_df).to_csv(f"{args.stl_dir}/results_global.csv")
    pd.DataFrame(prediciton_manual_df).to_csv(f"{args.stl_dir}/results_manual_global.csv")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stl_dir', required=True, help='Path to directory containg the stl files.')
    
    args = parser.parse_args()

    main(args)
