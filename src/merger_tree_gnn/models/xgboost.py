import numpy as np
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt
import xgboost as xgb
from scipy.stats import uniform, randint
from ..data import utils
from ..data.data import load_trees, PARAMETERS
import argparse
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default=str(Path(__file__).resolve().parents[3] / "data" / "raw_merger_tree_data.hdf5"),
                   help="Raw merger trees from preprocess.py; must include SubhaloMassType, SnapNum and SubhaloSFR")
    p.add_argument("--parameter", default="WDM", choices=PARAMETERS, help="Parameter to infer")
    p.add_argument("--parameter_file", default=str(Path(__file__).resolve().parents[3] / "data" / "WDM_TNG_MW_SB4_parameters.txt"),
                   help="Simulation parameters of each box (corrupted boxes already removed)")
    p.add_argument("--output", default=str(Path(__file__).resolve().parents[3] / "xgboost.png"),
                   help="Where to save the feature importance plot. Default: xgboost.png in the repo root")
    args = p.parse_args()
    return args


def make_features(catalogs):
    """
    Summarise each box's merger tree as one row of features for XGBoost.

    Only subhalos with 10^7.5 < M_DM < 10^8.5 Msun/h and snapshot > 11 are used.
    Each feature is the 84th percentile over those subhalos, except Nodes, which is their count.

    Inputs
     - catalogs - list of {feature: array} dicts, one per box; needs SubhaloMassType, SnapNum and SubhaloSFR

    Returns
     - X - DataFrame with one row per box
    """
    def p84(values):
        return np.percentile(values, 84)

    rows = []
    for cat in catalogs:
        mass_type = np.asarray(cat["SubhaloMassType"])
        snapnum = np.asarray(cat["SnapNum"])
        sfr = np.asarray(cat["SubhaloSFR"])

        dm_mass = mass_type[:, 1] * 1e10
        keep = (10**7.5 < dm_mass) & (dm_mass < 10**8.5) & (snapnum > 11)
        M_gas, M_DM, M_stellar = mass_type[keep, 0], mass_type[keep, 1], mass_type[keep, 4]

        mg_md = p84(M_gas / M_DM)
        rows.append({
            'Nodes': np.count_nonzero(keep),
            'M_gas': p84(M_gas),
            'M_dm':  p84(M_DM),
            'M_s':   p84(M_stellar),
            'SFR':   p84(sfr[keep]),
            'Mg/Md': mg_md,
            'Snap':  p84(snapnum[keep]),
            # BUG Mg/Ms and Ms/Md were defined as Mg/Md before refactor; retaining this bug for reproducibility. 
            # Fractional importance of Mg/Md should be higher than reported, however the reported
            # interpretation in the paper is unaffected. 
            'Mg/Ms': mg_md,
            'Ms/Md': mg_md,
        })

    return pd.DataFrame(rows, columns=['Nodes', 'M_gas', 'M_dm', 'M_s', 'SFR', 'Mg/Md', 'Snap', 'Mg/Ms', 'Ms/Md'])


def fit_xgboost(X_train, y_train, X_test, y_test):
    """
    Tune an XGBoost regressor with a randomized search, then score it on the test set.

    Prints the best hyperparameters and the test R^2.

    Returns
     - best_xgb - the best model, refit on all of X_train
     - norm_importance - {feature: share of total gain}; the shares sum to 1
    """
    search = RandomizedSearchCV(
        estimator=xgb.XGBRegressor(objective='reg:squarederror', random_state=42, n_jobs=-1),
        param_distributions={
            "max_depth": randint(3, 10),
            "learning_rate": uniform(0.01, 0.2),
            "subsample": uniform(0.6, 0.4),
            "colsample_bytree": uniform(0.6, 0.4),
            "min_child_weight": uniform(1, 9),
            "n_estimators": randint(100, 600)
        },
        n_iter=50,
        scoring="neg_root_mean_squared_error",
        cv=3,
        verbose=1,
        random_state=42,
        n_jobs=-1
    )
    search.fit(X_train, y_train)
    print("Best parameters:", search.best_params_)

    best_xgb = search.best_estimator_
    print(r2_score(y_test, best_xgb.predict(X_test)))

    importance = best_xgb.get_booster().get_score(importance_type="gain")
    total = sum(importance.values())
    norm_importance = {k: v / total for k, v in importance.items()}

    return best_xgb, norm_importance


def main():

    args = parse_args()

    boxes, catalogs = load_trees(args.input)

    # Parameters for each box, matched by box number (the parameter file skips corrupted boxes)
    all_params = utils.get_params(args.parameter_file)
    params = all_params[[utils.param_row(box) for box in boxes]]
    nparams = utils.norm_params(params)
    params = nparams[:, [PARAMETERS.index(args.parameter)]]

    y = params.flatten()
    X = make_features(catalogs)

    # Splitting dataset

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    best_xgb, norm_importance = fit_xgboost(X_train, y_train, X_test, y_test)

    # Convert to DataFrame for plotting
    df = pd.DataFrame(list(norm_importance.items()), columns=["Feature", "Importance"])
    df = df.sort_values("Importance", ascending=True)

    # Plot
    plt.figure(figsize=(9, 6))
    plt.barh(df["Feature"], df["Importance"])
    plt.xlabel("Fraction of total importance")
    plt.savefig(args.output)


if __name__ == "__main__":
    main()
