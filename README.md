# Merger Tree Graph Neural Network 

<img src="treefig-1.png" width="300" title="Visualization of an example merger tree."/>

## Overview
This repository contains the code used in Leisher et al. 2025 to train Graph Neural Networks (GNNs) on merger tree histories taken from >1000 cosmological simulations within the DREAMS project. The models are able to infer the WDM particle mass parameters used in each simulation from these histories alone, which illuminates how DM properties are correlated to galaxy evolution. 

## Installation
The project is managed with [uv](https://docs.astral.sh/uv/) and needs Python 3.13. From CLI:
```
git clone https://github.com/NSF-Simons-CosmicAI-Institute/merger_tree_gnn.git
cd merger_tree_gnn
uv sync
```
On Linux this installs the CUDA 13.2 build of torch. Dependencies (see `pyproject.toml`): `numpy`, `scipy`, `pandas`, `matplotlib`, `h5py`, `torch`, `torch_geometric`, `optuna`, `scikit-learn`, `xgboost`.

## Repository layout
```
data/
  WDM_TNG_MW_SB4_parameters.txt   simulation parameters of each box
src/merger_tree_gnn/
  data/
    preprocess.py   1. walk the merger trees and save subhalo features
    data.py         2. turn the merger trees into graphs
    utils.py        helper functions (DREAMS data loading, parameters)
  models/
    train_gnn.py    3. train the GNN, tune it with Optuna, optionally bootstrap it
    gnn.py          the GNN model and its training and testing loops
    xgboost.py      XGBoost comparison model
    utils.py        train/validation/test split
scripts/
  run.sh                    example Slurm job: builds the data, then trains the GNN
```

## Usage
Each script is run as a module from the repository root, e.g. `uv run python -m merger_tree_gnn.data.preprocess`. All arguments are optional; run a script with `--help` to see them. By default each step reads the previous step's output, so the steps can be run in order without arguments. Arguments named `--input` and `--output` are file paths; arguments ending in `_dir` are directories.

### 1. `merger_tree_gnn.data.preprocess`
Walks the merger tree of the Milky Way-mass halo in each simulation box, starting at snapshot 90 (z=0) and following every branch back in time, and saves chosen subhalo features from every subhalo along the tree.
- `--tree_dir`: directory holding `box_<n>/tree_extended.hdf5` and `box_<n>/fof_subhalo_tab_090.hdf5` for each box. Default: `/standard/DREAMS/FOF_Subfind/WDM/MW_zooms/SB4`.
- `--num_boxes`: process boxes 0 to `num_boxes`-1. Default: 1024.
- `--skip_boxes`: boxes to skip. Default: the 17 boxes with corrupted data (as of 11/25); their entries have already been removed from the parameter file.
- `--features`: the subhalo features to save. Follow the [TNG documentation](https://www.tng-project.org/data/docs/specifications/#sec4a) for the SubLink and Subfind catalogs. Default: `SnapNum SubhaloID DescendantID SubhaloSFR SubhaloMassType`. `SnapNum`, `SubhaloID` and `DescendantID` are needed to build the graphs; `xgboost.py` also needs `SubhaloSFR` and `SubhaloMassType`.
- `--output`: default `data/raw_merger_tree_data.hdf5`. One HDF5 group per box (`box_<n>`), with one dataset per feature. Boxes that fail to load are reported at the end and left out.

### 2. `merger_tree_gnn.data.data`
Turns each box's merger tree into a PyTorch Geometric graph, with the chosen parameter attached as the target.
- `--input`: default `data/raw_merger_tree_data.hdf5`.
- `--parameter`: the parameter to attach to each graph, which becomes the target of the GNN: `WDM`, `SN1`, `SN2` or `AGN`. Default: `WDM`.
- `--parameter_file`: default `data/WDM_TNG_MW_SB4_parameters.txt`. Parameters are matched to boxes by box number.
- `--edges_structure`: `normal` (edges directed backwards in time, from each subhalo to its progenitor) or `flattened_tree` (the flattened tree structures used in Leisher et al. 2025). Default: `normal`.
- `--features`: the node features to put in the graphs. Default: every feature saved in step 1.
- `--output`: default `data/merger_tree_graph_data.pt`, holding `{"graphs": [...], "node_features": [...]}`, where `node_features` names the feature of each column of the node features. Read it with `torch.load(path, weights_only=False)`.

### 3. `merger_tree_gnn.models.train_gnn`
Trains the GNN to infer the parameter attached to the graphs. It first trains with default hyperparameters, then tunes the hyperparameters with Optuna. With the defaults and ~1000 graphs this takes ~70 hours on a GPU (see `scripts/run.sh`).
- `--input`: default `data/merger_tree_graph_data.pt`.
- `--features`: the node features to train on, chosen from those in `--input`. Features with several components, such as `SubhaloMassType`, use all of them. Default: `SnapNum`.
- `--name`: name the model weights, outputs and Optuna study are saved under. Use a unique name for each setup. Default: the start time.
- `--n_epochs` (default 1000), `--n_trials` (default 50), `--batch_size` (default 32), `--train_split`/`--val_split`/`--test_split` (default 0.8/0.1/0.1).
- `--initial_train`/`--no-initial_train`, `--run_tuning`/`--no-run_tuning`: turn the first training run or the tuning off.
- `--n_bootstrap N`: after tuning, retrain the GNN N times with the best trial's hyperparameters, each time on a bootstrap resample of the boxes, to estimate the variance of the test metrics. To bootstrap a study from an earlier run without retraining or tuning, use the same `--name` with `--no-initial_train --no-run_tuning --n_bootstrap 50`.
- `--model_dir`, `--output_dir`, `--database_dir`: where model weights, outputs and the Optuna database are saved. Default: `Models`, `Outputs` and `Databases` in the repository root.
- Outputs: the best trial is printed after tuning. Predictions, true values, predicted errors and the training and validation losses are saved to `--output_dir` as `.npy` files; the bootstrap's R-squared, RMSE and MAE for each fit are saved to `<output_dir>/<name>_bootstrap_results` (a pickled dictionary).

### `merger_tree_gnn.models.xgboost`
Trains an XGBoost model to predict a parameter from summary statistics of each merger tree, tunes it with a random search, prints the best hyperparameters and the test R-squared, and plots the normalized feature importance. Only subhalos with dark matter mass between 10^7.5 and 10^8.5 Msun/h after snapshot 11 are used. It runs quickly on a CPU.
- `--input`: default `data/raw_merger_tree_data.hdf5`; must include `SubhaloMassType`, `SnapNum` and `SubhaloSFR`.
- `--parameter` (default `WDM`) and `--parameter_file`: as in step 2.
- `--output`: where to save the feature importance plot. Default: `xgboost.png` in the repository root.

## Note
These scripts are all set up to be run on an HPC cluster with data from the DREAMS SB4 WDM MW zoom-in simulation suite. These scripts could be adapted to run either on different suites within DREAMS or different simulations altogether. Please feel free to reach out to ilemleisher@gmail.com with any questions about usage or adapting the codes.

## Citation

If you use this code, please link this repository and cite https://iopscience.iop.org/article/10.3847/1538-4357/ae7bec. BibTeX:
```
@ARTICLE{2026ApJ..1005..186L,
       author = {{Leisher}, Ilem and {Torrey}, Paul and {Garcia}, Alex M. and {Rose}, Jonah C. and {Villaescusa-Navarro}, Francisco and {Lubberts}, Zachary and {Farahi}, Arya and {O'Neil}, Stephanie and {Shen}, Xuejian and {Mostow}, Olivia and et al.},
        title = "{Linking Warm Dark Matter to Merger Tree Histories via Deep Learning Networks}",
      journal = {\apj},
     keywords = {Galaxy formation, Warm dark matter, Galaxy dark matter halos, Neural networks, Astrophysics of Galaxies},
         year = 2026,
        month = jul,
       volume = {1005},
       number = {2},
          eid = {186},
        pages = {186},
          doi = {10.3847/1538-4357/ae7bec},
archivePrefix = {arXiv},
       eprint = {2511.05367},
 primaryClass = {astro-ph.GA},
       adsurl = {https://scixplorer.org/abs/2026ApJ..1005..186L},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}


```
