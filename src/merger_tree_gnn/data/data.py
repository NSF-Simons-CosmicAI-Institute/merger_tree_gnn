import numpy as np
import torch, h5py
from torch_geometric.data import Data
import argparse
from . import utils
from pathlib import Path


# Simulation parameters, in the column order of the parameter file
PARAMETERS = ["WDM", "SN1", "SN2", "AGN"]
# Different edge constructions
EDGE_STRUCTURES = ["normal","flattened_tree"]


def load_trees(path):
    """
    Read the raw merger trees written by preprocess.py.

    Returns
     - boxes - sorted list of box numbers in the file
     - catalogs - list of {feature: array} dicts, one per box, in the same order as boxes
    """
    with h5py.File(path, 'r') as f:
        boxes = sorted(int(name.removeprefix('box_')) for name in f)
        catalogs = [{key: ds[:] for key, ds in f[f'box_{box}'].items()} for box in boxes]
    return boxes, catalogs


## Creating dataset from loaded data
def create_dataset(cat, params, edges_structure, features):
    """
    This function turns DREAMS catalogs into pytorch_geometric Data objects which contain the node, edge, and graph data and the correct parameter values for each graph.
    These Data objects can then be used to create pytorch_geometric DataLoader objects that will load the data during training.

    Inputs
     - cat - the raw merger tree dataset for a single simulation box
     - params - an array of correct parameter values that will be used during training
     - edges_structure - which edges to draw, one of EDGE_STRUCTURES
     - features - keys of cat to use as node features; 2-D fields add one column per component

    Results
     - graph - a pytorch_geometric Data object containing the node, edge, graph, and parameter values
    """
    
    # Required info for creating graphs
    snap = cat['SnapNum']
    subid = cat['SubhaloID']
    desid = cat['DescendantID']

    nodes = []

    for key in features:
        if type(cat[key][0]) == np.ndarray:
            for dim in range(len(cat[key][0])):
                nodes.append([i[dim] for i in cat[key]])
        else:
            nodes.append(cat[key])
    
    nodes_tuple = tuple(nodes)

    data = np.column_stack(nodes_tuple) #Node features associated with each node in the graph
    x = torch.tensor(data, dtype=torch.float32)
        
    ngal = len(snap)
    u = np.log10(ngal).reshape(1,1)
    u = torch.tensor(u, dtype=torch.float32)

    y = np.reshape(params, (1,params.shape[0]))
    y = torch.tensor(y, dtype=torch.float32)

    edge_index = get_edges(subid,desid,edges_structure)
    edge_index = torch.tensor(edge_index, dtype=torch.long)

    edge_attr=np.ones((edge_index.shape[1],3))
    edge_attr = torch.tensor(edge_attr, dtype=torch.float32)
    
    graph = Data(x=x, y=y, u=u, edge_index=edge_index,edge_attr=edge_attr)

    return graph


def get_edges(subid,desid,edges_structure):

    """
    Create the edges of one merger tree graph.

    Inputs
     - subid - list of subhalo ids from a single merger tree
     - desid - list of subhalo descendant ids from a single merger tree
     - edges_structure - "normal": edges directed backwards in time, from a subhalo to its progenitor;
                         "flattened_tree": a chain linking each node to the next one in visiting order

    Returns
     - edge_index - Nx2 array of indecies which point to a pair nodes connected by an edge
    """


    start_edges = []
    end_edges = []

    if edges_structure == "flattened_tree": # Draw arbitrary edges (for flattened tree test)
        for i in range(len(subid)):
            if i != len(subid) and i != len(subid)-1:
                start_edges.append([i])
                end_edges.append([i+1])
        
    elif edges_structure == "normal": # Draw edges directed backwards in time
        desid_to_idx = {}
        for j, did in enumerate(desid):
            desid_to_idx[did] = j
        
        for i, sid in enumerate(subid):
            if sid in desid_to_idx:
                start_edges.append(i)
                end_edges.append(desid_to_idx[sid])
    
    
    edges = []
    edges.append(start_edges)
    edges.append(end_edges)
    
    edge_index = np.array(edges)

    #reformat for pytorch
    edge_index = edge_index.reshape((2,-1)).astype(int)

    edge_index = edge_index.astype(int)

    return edge_index


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default=str(Path(__file__).resolve().parents[3] / "data" / "raw_merger_tree_data.hdf5"), help="Raw merger trees from preprocess.py")
    p.add_argument("--parameter", default="WDM", choices=PARAMETERS, help="Parameter attached to each graph to infer")
    p.add_argument("--parameter_file", default=str(Path(__file__).resolve().parents[3] / "data" / "WDM_TNG_MW_SB4_parameters.txt"),
                   help="Simulation parameters of each box (corrupted boxes already removed)")
    p.add_argument("--edges_structure", default="normal", choices=EDGE_STRUCTURES,
                   help="normal: edges from each subhalo to its progenitor, backwards in time; "
                        "flattened_tree: a chain through the nodes in visiting order")
    p.add_argument("--features", nargs="+",
                   help="What halo features to use as node features, e.g., SubhaloMass. "
                        "Must have been saved by preprocess.py. Default: every feature in --input")
    p.add_argument("--output", default=str(Path(__file__).resolve().parents[3] / "data" / "merger_tree_graph_data.pt"),
                   help="Where to save the graphs, as {'graphs': [...], 'node_features': [...]} "
                        "(read back with torch.load(path, weights_only=False))")
    args = p.parse_args()
    return args


def main():

    args = parse_args()

    boxes, catalogs = load_trees(args.input)

    # Default to every saved feature, in the order preprocess.py was given them
    with h5py.File(args.input, 'r') as f:
        saved = [str(key) for key in f.attrs['features']]
    features = args.features or saved
    missing = [key for key in features if key not in saved]
    if missing:
        raise SystemExit(f"Features {missing} are not in {args.input}; it has {saved}")

    # Parameters for each box, matched by box number (the parameter file skips corrupted boxes)
    all_params = utils.get_params(args.parameter_file)
    params = all_params[[utils.param_row(box) for box in boxes]]
    nparams = utils.norm_params(params)
  
    # Keep only the target parameter's column, as an (N, 1) array
    params = nparams[:, [PARAMETERS.index(args.parameter)]]
    
    # Create dataset
    dataset = []
    for i in range(len(catalogs)):
        dataset.append(create_dataset(catalogs[i], params[i], args.edges_structure, features))

    # Field each column of x came from, in order; 2-D fields (e.g. SubhaloMassType) fill several columns.
    # train_gnn.py uses this to pick its node features by name.
    node_features = []
    for key in features:
        values = catalogs[0][key]
        node_features += [key] * (values.shape[1] if values.ndim == 2 else 1)

    torch.save({"graphs": dataset, "node_features": node_features}, args.output)


if __name__ == "__main__":
    main()
