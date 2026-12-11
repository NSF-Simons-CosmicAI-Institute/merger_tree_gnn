#!/bin/bash
#SBATCH --gres=gpu
#SBATCH --job-name=[job name]           # Job name (keep to <= 8 characters)
#SBATCH --account=[account]             # Account to charge
#SBATCH --partition=gpu                 # Partition to run on
#SBATCH --ntasks=1                      # Run on a single CPU
#SBATCH --mem=64gb                      # Job memory request
#SBATCH --time=72:00:00                 # Time limit hrs:min:sec
#SBATCH --output=out_%j.log             # Standard output and error log
#SBATCH --mail-type=ALL                 # Mail events (NONE, BEGIN, END, FAIL, ALL)
#SBATCH --mail-user=[email]             # Where to send mail
pwd; hostname; date

# Example job: train the GNN with the default epochs (1000) and Optuna trials (50).
# Run from the directory that contains the repository; uses the uv environment in pyproject.toml.
cd merger_tree_gnn

# Steps 1 and 2 build data/raw_merger_tree_data.hdf5 and data/merger_tree_graph_data.pt.
# They only need to be run once (they do not need a GPU):
uv run python -m merger_tree_gnn.data.preprocess
uv run python -m merger_tree_gnn.data.data --parameter WDM

# Step 3: train, then tune hyperparameters. Use a unique --name for each setup;
# model weights, outputs and the Optuna study are saved under it.
uv run python -m merger_tree_gnn.models.train_gnn --name [run name] --features SnapNum

# To bootstrap the best trial of that study afterwards, as a separate job:
# uv run python -m merger_tree_gnn.models.train_gnn --name [run name] --features SnapNum \
#     --no-initial_train --no-run_tuning --n_bootstrap 50

date
