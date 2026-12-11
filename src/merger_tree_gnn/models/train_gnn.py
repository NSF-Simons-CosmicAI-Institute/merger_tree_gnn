import numpy as np
import os, optuna, torch, pickle, random, copy
from torch_geometric.loader import DataLoader
import argparse
from pathlib import Path
from datetime import datetime
from . import utils
from . import gnn


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--initial_train", default=True, action=argparse.BooleanOptionalAction,
                   help="Train once with the default hyperparameters first (turn off with --no-initial_train)")
    p.add_argument("--run_tuning", default=True, action=argparse.BooleanOptionalAction,
                   help="Run hyperparameter tuning after the first training (turn off with --no-run_tuning)")
    p.add_argument("--n_bootstrap", type=int, default=0,
                   help="Number of bootstrap fits of the best trial's hyperparameters, to estimate the "
                        "variance of the test metrics. Uses the Optuna study --name. Default 0: no bootstrap")
    p.add_argument("--input", default=str(Path(__file__).resolve().parents[3] / "data" / "merger_tree_graph_data.pt"),
                   help="Graphs from data.py")
    p.add_argument("--features", nargs="+", default=["SnapNum"],
                   help="Node features to train on, e.g. SnapNum SubhaloMassType. Must be among the node "
                        "features in --input (data.py --features); 2-D fields use all their components")
    p.add_argument("--n_trials", type=int, default=50, help="Number of Optuna tuning trials")
    p.add_argument("--n_epochs", type=int, default=1000, help="Epochs per training run")
    p.add_argument("--train_split", type=float, default=0.8, help="Fraction of boxes used for training")
    p.add_argument("--val_split", type=float, default=0.1, help="Fraction of boxes used for validation")
    p.add_argument("--test_split", type=float, default=0.1, help="Fraction of boxes used for testing")
    p.add_argument("--batch_size", type=int, default=32, help="Graphs per batch")
    p.add_argument("--model_dir", default=str(Path(__file__).resolve().parents[3] / "Models"),
                   help="Where model weights are saved")
    p.add_argument("--output_dir", default=str(Path(__file__).resolve().parents[3] / "Outputs"),
                   help="Where predictions and losses are saved")
    p.add_argument("--database_dir", default=str(Path(__file__).resolve().parents[3] / "Databases"),
                   help="Where the Optuna study database is saved")
    p.add_argument("--name", default=datetime.now().strftime("%Y-%m-%d_%H-%M-%S"),
                   help="Name the model, outputs and Optuna study are saved under. Default: the start time")
    args = p.parse_args()
    return args


def objective(trial, dataset, hparams, args, device):
    """
    This function is given to optuna to tune hyperparameters. Given the current trial, optuna will suggest new hyperparameters for this training session.
    
    Inputs
     - trial - an optuna object containing information on the current training session
     
    Returns
     - test_loss - the log loss from the testing dataset, used to compare trials and choose hyperparameters
    """
    hparams.learning_rate = trial.suggest_float("learning_rate", 1e-7, 1e-3, log=True)
    hparams.weight_decay = trial.suggest_float("weight_decay", 1e-9, 1e-6, log=True)
    hparams.n_layers = trial.suggest_int("n_layers", 1, 5)
    hparams.hidden_channels = trial.suggest_categorical("hidden_channels", [64, 128, 256, 512])
        
    model = gnn.GNN(node_features=dataset[0].x.shape[1],
            n_layers=hparams.n_layers,
            hidden_channels=hparams.hidden_channels,
            dim_out=2,
            only_positions=False)
    
    model.to(device)
        
    train_data, valid_data, test_data = utils.split_dataset(dataset, args.train_split, args.val_split, args.test_split)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    valid_loader = DataLoader(valid_data, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=args.batch_size, shuffle=True)
    
    train_losses, valid_losses = gnn.train_model(model, train_loader, valid_loader, hparams, device)
    
    np.save(hparams.output_path("train_loss"), train_losses)
    np.save(hparams.output_path("valid_loss"), valid_losses)
    
    state_dict = torch.load(hparams.model_path(), map_location=device)
    model.load_state_dict(state_dict)
    
    test_loss, _ = gnn.test(test_loader, model, hparams, device)
    
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    return test_loss


def bootstrap_split(dataset, valid_frac=0.5):
    n = len(dataset)

    # bootstrap training indices
    train_indices = np.random.choice(n, size=n, replace=True)

    # out-of-bag indices
    oob_indices = np.setdiff1d(np.arange(n), np.unique(train_indices))

    # shuffle OOB
    np.random.shuffle(oob_indices)

    # split OOB into validation/test
    split = int(valid_frac * len(oob_indices))

    valid_indices = oob_indices[:split]
    test_indices  = oob_indices[split:]

    train_data = [dataset[i] for i in train_indices]
    valid_data = [dataset[i] for i in valid_indices]
    test_data  = [dataset[i] for i in test_indices]

    return train_data, valid_data, test_data


def run_bootstrap(dataset, hparams, B, device, batch_size):

    np.random.seed(42)

    r2_scores = []
    rmse_scores = []
    mae_scores = []

    base_model = gnn.GNN(
        node_features=dataset[0].x.shape[1],
        n_layers=hparams.n_layers,
        hidden_channels=hparams.hidden_channels,
        dim_out=2,
        only_positions=False
    )

    base_model.to(device)
    base_state = copy.deepcopy(base_model.state_dict())

    for b in range(B):

        print(f"\n=== Bootstrap {b+1}/{B} ===")

        np.random.seed(42 + b) # for reproducibility 
        torch.manual_seed(42 + b)
        random.seed(42 + b)
        
        # fresh bootstrap split
        train_data, valid_data, test_data = bootstrap_split(dataset)

        train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
        valid_loader = DataLoader(valid_data, batch_size=batch_size, shuffle=True)
        test_loader  = DataLoader(test_data,  batch_size=batch_size, shuffle=False)

        model = gnn.GNN(
            node_features=dataset[0].x.shape[1],
            n_layers=hparams.n_layers,
            hidden_channels=hparams.hidden_channels,
            dim_out=2,
            only_positions=False
        )

        model.load_state_dict(base_state)
        model.to(device)

        original_name = hparams.study_name
        hparams.study_name = original_name + f"_boot{b}"

        gnn.train_model(model, train_loader, valid_loader, hparams, device)

        state_dict = torch.load(
            hparams.model_path(),
            map_location=device
        )

        model.load_state_dict(state_dict)

        # run test
        test_loss, err = gnn.test(test_loader, model, hparams, device)

        preds = np.load(
            hparams.output_path("outputs")
        )

        trues = np.load(
            hparams.output_path("trues")
        )

        preds = preds[:,0]
        trues = trues[:,0]

        # metrics
        rmse = np.sqrt(np.mean((preds - trues)**2))
        mae = np.mean(np.abs(preds - trues))

        ss_res = np.sum((trues - preds)**2)
        ss_tot = np.sum((trues - np.mean(trues))**2)

        r2 = 1 - ss_res / ss_tot

        r2_scores.append(r2)
        rmse_scores.append(rmse)
        mae_scores.append(mae)

        hparams.study_name = original_name

    return {
        "r2": np.array(r2_scores),
        "rmse": np.array(rmse_scores),
        "mae": np.array(mae_scores),
    }


def main():

    args = parse_args()

    # Move to gpu/cpu
    if torch.cuda.is_available():
        device = torch.device('cuda') #gpu
    else:
        device = torch.device('cpu')
    print(device)

    # weights_only=False is needed to load PyG Data objects; only use it on files you made yourself
    saved = torch.load(args.input, weights_only=False)
    dataset = saved["graphs"]

    # Keep only the requested node features, in the order given
    available = saved["node_features"]
    missing = [key for key in args.features if key not in available]
    if missing:
        raise SystemExit(f"Node features {missing} are not in {args.input}; it has {list(dict.fromkeys(available))}")
    columns = [i for key in args.features for i, name in enumerate(available) if name == key]
    for graph in dataset:
        graph.x = graph.x[:, columns]
    # split_dataset shuffles dataset in place; the bootstrap uses the graphs in their saved (box) order
    dataset_in_box_order = list(dataset)
    
    train_data, valid_data, test_data = utils.split_dataset(dataset, args.train_split, args.val_split, args.test_split)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True) 
    valid_loader = DataLoader(valid_data, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=args.batch_size, shuffle=True)
    
    # Initial hyperparameters
    lr = 7e-4      #learning rate
    wd = 2e-8      #weight decay
    nl = 2         #number of layers
    hc = 512       #hidden channels (power of 2)
    hparams = gnn.Hyperparameters(lr, wd, nl, hc, args.n_epochs, args.name,
                              model_dir=args.model_dir, output_dir=args.output_dir)

    os.makedirs(args.model_dir, exist_ok=True)
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.database_dir, exist_ok=True)
    
    if args.initial_train:

        # Create GNN with the on hyperparameters
        model = gnn.GNN(node_features=dataset[0].x.shape[1],
                    n_layers=hparams.n_layers,
                    hidden_channels=hparams.hidden_channels,
                    dim_out=2,
                    only_positions=False)

        model.to(device)

        # Initial training
        train_losses, valid_losses = gnn.train_model(model, train_loader, valid_loader, hparams, device)
        
        state_dict = torch.load(hparams.model_path(), map_location=device)
        model.load_state_dict(state_dict)
        
        test_loss, _ = gnn.test(test_loader, model, hparams, device)
        valid_loss = np.min(valid_losses)
        train_loss = train_losses[np.argmin(valid_losses)]
        print(train_loss, valid_loss, test_loss)

    if args.run_tuning or args.n_bootstrap > 0:
        
        # Hyperparameter tuning: multiple trials
        storage = f"sqlite:///{os.path.abspath(args.database_dir)}/optuna_{args.name}"
        sampler = optuna.samplers.TPESampler(n_startup_trials=args.n_trials//3)
        study = optuna.create_study(study_name=args.name, sampler=sampler, storage=storage, load_if_exists=True)
        
        if args.run_tuning:
            study.optimize(lambda trial: objective(trial, dataset, hparams, args, device),
                           args.n_trials, gc_after_trial=True)
        
        trials = study.trials
        if not trials:
            raise SystemExit(f"Optuna study '{args.name}' in {args.database_dir} has no trials; run with tuning first")
        losses = [el.value for el in trials]
        print([x for x in losses if x != None])
        best_idx = np.argsort([x for x in losses if x != None])[0]
        best_trial = trials[best_idx]
        print(best_trial) # Prints the best trial after hyperparameter tuning

    if args.n_bootstrap > 0:

        # Bootstrap: retrain with the best trial's hyperparameters on resampled data
        boot_hparams = gnn.Hyperparameters(
            lr=best_trial.params["learning_rate"],
            wd=best_trial.params["weight_decay"],
            nl=best_trial.params["n_layers"],
            hc=best_trial.params["hidden_channels"],
            ne=args.n_epochs,
            name=args.name,
            model_dir=args.model_dir,
            output_dir=args.output_dir
        )

        print(boot_hparams)

        results = run_bootstrap(dataset_in_box_order, boot_hparams, args.n_bootstrap, device, args.batch_size)

        with open(os.path.join(args.output_dir, args.name + "_bootstrap_results"), 'wb') as f:
            pickle.dump(results, f)


if __name__ == "__main__":
    main()