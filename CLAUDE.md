# CLAUDE.md

Code for Leisher et al. 2025: a GNN (and an XGBoost comparison) that infers DREAMS simulation parameters from Milky Way merger trees. See README.md for what each script does and its arguments.

## Pipeline
Run each step as a module from the repo root; each step's default `--input` is the previous step's default `--output`.
1. `uv run python -m merger_tree_gnn.data.preprocess` → `data/raw_merger_tree_data.hdf5` (group `box_<n>` per box, dataset per feature)
2. `uv run python -m merger_tree_gnn.data.data` → `data/merger_tree_graph_data.pt` (`{"graphs", "node_features"}`)
3. `uv run python -m merger_tree_gnn.models.train_gnn` (training, Optuna tuning, `--n_bootstrap`)
   `uv run python -m merger_tree_gnn.models.xgboost` reads the step 1 file.

Modules use relative imports (`from . import utils`, `from ..data import utils`), so they must be run with `-m`, not as files.

## Rules
- **Results must stay identical to the original code** (git `HEAD`: `data/merger_tree_script.py`, `data/graph_script.py`, `data/dreams.py`, `gnn/gnn_script.py`, `gnn/gnn_bootstrap.py`, `gnn/xgboost.py`). Refactors may change structure, arguments and file formats, never computed values, data order, random seeds or which boxes are kept. Check any change against the original.
- **Known bugs are kept on purpose** to reproduce the published results. Do not fix them unless asked:
  - `xgboost.make_features`: `Mg/Ms` and `Ms/Md` equal `Mg/Md`.
  - `data.get_edges` (`normal`): at each merger only the last-visited progenitor is linked to its descendant (dict overwrite).
  - `models/utils.split_dataset` shuffles the list in place, so each call gives a different split; `objective` re-splits every trial and returns the *test* loss to Optuna.
  - `train_gnn` picks the best trial with `np.argsort` over the non-`None` losses but indexes all trials.
  - `walk_tree` locates the MW subhalo exactly as the original did (FOF catalog, 18 SubLink keys); those reads decide which boxes fail and are dropped.
- One deliberate deviation: `torch_scatter` was replaced by `torch_geometric.utils.scatter` in `gnn.NodeModel`, because no prebuilt `torch_scatter` loads on the cluster (glibc 2.28) with a Blackwell-capable CUDA. Forward values are the same; when nodes tie for the maximum in max pooling, the gradient is now split between them instead of going to one, so training differs slightly. PyG warns that `torch-scatter` "was not found"; that is expected.
- Parameters are matched to boxes with `utils.param_row(box)`: `WDM_TNG_MW_SB4_parameters.txt` has the 17 `CORRUPTED_BOXES` removed, so row k is the k-th non-corrupted box.

## Conventions
- Arguments: `--input`/`--output` are file paths, `--*_dir` are directories; every argument has help text; path defaults are relative to the repo root via `Path(__file__).resolve().parents[3]`.
- `--features` means: fields to save (`preprocess`), node features to build (`data`), node features to train on (`train_gnn`, which selects columns by the saved `node_features` names).
- Parameter names: `WDM`, `SN1`, `SN2`, `AGN` (`data.PARAMETERS`, the parameter file's column order).

## Testing
The DREAMS data (`/standard/DREAMS`) is not available everywhere. Test on small synthetic SubLink-style trees (contiguous `SubhaloID`s per tree, `FirstProgenitorID`/`NextProgenitorID` links, plus a `fof_subhalo_tab_090.hdf5`), and compare outputs with the original scripts from git `HEAD`.
