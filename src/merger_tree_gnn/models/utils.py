import numpy as np
import os, optuna, torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
import torch_geometric as torchg
import random
import sys


def split_dataset(dataset, train_size, valid_size, test_size):
    """
    This function splits the simulations into training, validation, and testing sets. 
    The data are split at the simulation level so that the GNN cannot learn part of the parameter space it is tested on.
    
    Inputs:
     - dataset - pytorch_geometric Data objects; one for each simulation
     - train_size - the fractional proportion of training data (0,1) #most of data goes here, used to train nn
     - valid_size - the fractional proportion of validation data (0,1) #checking how well the nn is doing
     - test_size  - the fractional proportion of testing data (0,1) #data that gnn has never seen before, not part of training set. Makes prediction for each graph
     
    Returns:
     - train_dataset - pytorch_geometric Data objects randomly selected to be in the training set
     - valid_dataset - pytorch_geometric Data objects randomly selected to be in the validation set
     - test_dataset  - pytorch_geometric Data objects randomly selected to be in the testing set
    """

    random.seed(5)
    random.shuffle(dataset)
    
    ndata = len(dataset)
    split_valid = int(np.floor(valid_size * ndata))
    split_test = split_valid + int(np.floor(test_size * ndata))
    
    valid_dataset = dataset[:split_valid]
    test_dataset = dataset[split_valid:split_test]
    train_dataset = dataset[split_test:]
    
    return train_dataset, valid_dataset, test_dataset