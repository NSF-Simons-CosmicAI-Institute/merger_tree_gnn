import argparse, h5py, os
import numpy as np
from pathlib import Path
from . import utils


def walk_tree(tree_path, *args):
    """
    Walk the SubLink merger tree of the Milky Way-mass halo in one box, starting
    at snapshot 90 (z=0) and following every branch back in time.

    tree_path: path to the box's SubLink tree file (tree_extended.hdf5).
    args: subhalo fields to save, e.g. 'SubhaloMassType'. See
          https://www.tng-project.org/data/docs/specifications/#sec4a

    Returns {field: array with one entry per subhalo visited}, in visiting order:
      1. the MW subhalo, then its next progenitors (NPs);
      2. for each of those, its history (see add_history).
    """
    grpdir = os.path.dirname(tree_path)
    snapnr = 90

    # Locate the MW subhalo exactly as the original script did. These reads also decide which
    # boxes fail (and are left out): a missing or unreadable FOF catalog, no MW-mass halo in it,
    # or a tree file without any of these keys.
    keysel = ['SubhaloMass','GroupMassType','GroupFirstSub','GroupMass','GroupPos','SubhaloMassType']
    cat = utils.load_group_data(f'{grpdir}/fof_subhalo_tab_{snapnr:03}.hdf5', keysel)
    utils.get_MW_idx(cat)

    keys = ['FirstSubhaloInFOFGroupID','NextSubhaloInFOFGroupID','SubfindID',
            'DescendantID','MainLeafProgenitorID','SnapNum','SubhaloMassType',
            'SubhaloPos','SubhaloGrNr','TreeID','NextProgenitorID','Group_R_Crit200',
            'SubhaloID','GroupMassType','GroupPos', 'FirstProgenitorID', 'GroupFirstSub',
            'GroupMass']
    sublink = utils.load_slink(tree_path, keys)
    mw_idx = utils.get_MW_idx(sublink, tree=True)
    target = sublink['FirstSubhaloInFOFGroupID'][mw_idx]

    all_snaps = sublink['SnapNum']
    subhaloid = sublink['FirstSubhaloInFOFGroupID'][all_snaps == snapnr]
    matching_index = np.argmin(np.abs(subhaloid - target))
    root = np.arange(len(all_snaps))[all_snaps == snapnr][matching_index]

    subhalo_id       = sublink['SubhaloID']
    first_progenitor = sublink['FirstProgenitorID']
    next_progenitor  = sublink['NextProgenitorID']
    with h5py.File(tree_path, 'r') as tree_file:
        features = {key: tree_file[key][:] for key in args}

    # Subhalos in one tree are stored contiguously and in SubhaloID order,
    # so a subhalo ID converts to a row by its offset from the root.
    root_id = subhalo_id[root]

    def to_row(sub_id):
        return root + (sub_id - root_id)

    def next_progenitors(row):
        """Rows of the next progenitors chained from `row` (not including `row`)."""
        np_id = next_progenitor[row]
        while np_id != -1:
            row = to_row(np_id)
            yield row
            np_id = next_progenitor[row]

    starts = [root, *next_progenitors(root)]
    order = list(starts)

    def add_history(row):
        """Walk down the first-progenitor (FP) chain of `row`. At each step record the
        FP, then each of the FP's next progenitors, each followed by its own history."""
        fp_id = first_progenitor[row]
        while fp_id != -1:
            fp = to_row(fp_id)
            order.append(fp)
            for np_row in next_progenitors(fp):
                order.append(np_row)
                add_history(np_row)
            fp_id = first_progenitor[fp]

    for row in starts:
        add_history(row)

    return {key: values[order] for key, values in features.items()}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--tree_dir", default="/standard/DREAMS/FOF_Subfind/WDM/MW_zooms/SB4",
                   help="Directory holding box_<n>/tree_extended.hdf5 for each box")
    p.add_argument("--skip_boxes", nargs="+", type=int, default=utils.CORRUPTED_BOXES,
                   help="Boxes to skip. Default: the corrupted boxes (utils.CORRUPTED_BOXES)")
    p.add_argument("--num_boxes", type=int, default=1024, help="Process boxes 0 to num_boxes-1")
    p.add_argument("--features", default=["SnapNum", "SubhaloID", "DescendantID", "SubhaloSFR", "SubhaloMassType"], nargs="+",
                   help="Subhalo fields to save for each node, e.g. SubhaloMass. SnapNum, SubhaloID and DescendantID "
                        "are needed to build the graphs; xgboost.py also needs SubhaloSFR and SubhaloMassType")
    p.add_argument("--output", default=str(Path(__file__).resolve().parents[3] / "data" / "raw_merger_tree_data.hdf5"),
                   help="Where to save the raw merger trees (HDF5: one group per box, one dataset per feature)")
    args = p.parse_args()
    return args


def main():
    args = parse_args()

    out_path = args.output
    failed = []

    # One group per box (box_<n>), one dataset per feature. Each box is written
    # as soon as it is walked, so boxes already done survive a crash.
    with h5py.File(out_path, 'w') as out:
        out.attrs['features'] = args.features
        out.attrs['tree_dir'] = args.tree_dir

        for box in range(args.num_boxes):
            if box in args.skip_boxes:
                continue
            banner = f'## Box {box} ##'
            print('#' * len(banner))
            print(banner)
            print('#' * len(banner))
            tree_path = os.path.join(args.tree_dir, f"box_{box}", "tree_extended.hdf5")
            try:
                tree = walk_tree(tree_path, *args.features)
            except Exception as e:
                print(f"Box {box} failed, raised exception: {e}")
                failed.append(box)
                continue
            group = out.create_group(f"box_{box}")
            for key, values in tree.items():
                group.create_dataset(key, data=values, compression="gzip")

    print(f"Wrote {out_path}. {len(failed)} boxes failed: {failed}")


if __name__ == "__main__":
    main()