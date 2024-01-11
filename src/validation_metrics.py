import itertools

import numpy as np
import scipy.spatial as spatial

def point_wise_distances(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    return np.sqrt(np.sum((P-Q)**2, axis=1))

def minimal_distances(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    min_distances = np.zeros(P.shape[0], dtype=np.float32)
    for idx_pred in range(min_distances.shape[0]):
        min_distances[idx_pred] = np.min(np.sum((P[idx_pred, :] - Q)**2, axis=1))

    return np.sqrt(min_distances)

def fast_min_distances(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    min_distances, _ = spatial.cKDTree(Q).query(P, k=2, workers=-1)
    return np.sqrt(min_distances)

def signed_distances(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    tree = spatial.cKDTree(Q)
    signed_distances = np.zeros(P.shape[0])
    for i, point in enumerate(P):
        dist, idx = tree.query(point)
        direction = (Q[idx] - point) / dist
        signed_distances[i] = np.dot(direction, Q[idx] - point)
    return signed_distances

def signed_distances_CloudComPY(P_ply: str, Q_ply: str) -> np.ndarray:
 
    import cloudComPy as cc
    cc.initCC()

    params = cc.Cloud2MeshDistancesComputationParams()
    params.maxThreadCount=8
    params.octreeLevel=10
    params.signedDistances=True
    params.maxSearchDist=10

    cloud = cc.loadMesh(P_ply).getAssociatedCloud()
    mesh = cc.loadMesh(Q_ply)

    nsf = cloud.addScalarField("Temp. distances")
    cloud.setCurrentScalarField(nsf)

    ret = cc.DistanceComputationTools.computeCloud2MeshDistances(cloud, mesh, params)
    assert ret == 1
    dic = cloud.getScalarFieldDic()

    sf = cloud.getScalarField(dic['C2M absolute distances'])

    return np.array(sf.toNpArray())

def _completeness(distances: np.ndarray, threshhold: float=1.0) -> float:
    # completeness_score = np.sum(np.abs(distances) < threshhold) / distances.shape[0]  

    hist, bin_edges = np.histogram(distances, bins=1000, density=True)
    cumulative_distance_histogram = np.cumsum(hist * np.diff(bin_edges))

    completeness_score = cumulative_distance_histogram[bin_edges[:-1] <= threshhold][-1]  

    return completeness_score

def completeness(P: np.ndarray, Q: np.ndarray, threshhold: float=1.0) -> float:
    distances = minimal_distances(P, Q)
    return _completeness(distances, threshhold)

def _rmse(distances: np.ndarray) -> float:
    rmse_score = np.sqrt(np.sum(distances**2) / distances.shape[0])

    return rmse_score

def rmse(P: np.ndarray, Q: np.ndarray) -> float:
    distances = minimal_distances(P, Q)
    return _rmse(distances)

def _hausdorff(distances_direction1: np.ndarray, distances_direction2: np.ndarray = None) -> float:
    hausdorff_score = np.max(distances_direction1)
    if distances_direction2 is not None:
        hausdorff_score = np.max([hausdorff_score, np.max(distances_direction2)])

    return hausdorff_score

def hausdorff(P: np.ndarray, Q: np.ndarray) -> float:
    distances_direction1 = minimal_distances(P, Q)
    distances_direction2 = minimal_distances(Q, P)
    return _hausdorff(distances_direction1, distances_direction2)

def _chamfer_distance(distances_direction1: np.ndarray, distances_direction2: np.ndarray) -> float:
    return  np.mean(distances_direction1) + np.mean(distances_direction2)

def chamfer_distance(P: np.ndarray, Q: np.ndarray) -> float:
    distances_direction1 = minimal_distances(P, Q)
    distances_direction2 = minimal_distances(Q, P)

    return _chamfer_distance(distances_direction1, distances_direction2)
