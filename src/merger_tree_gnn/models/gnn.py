import numpy as np
import os, torch
import torch_geometric as torchg
from torch_geometric.utils import scatter


class Hyperparameters():
    """
    This object acts as a container for the hyperparameters that are used during training.
    This object is also used to name files that are stored during training and testing.
    """
    def __init__(self, lr, wd, nl, hc, ne, name, model_dir="Models", output_dir="Outputs"):
        
        self.learning_rate = lr
        self.weight_decay = wd
        self.n_layers = nl
        self.hidden_channels = hc
        self.n_epochs = ne
        self.study_name = name
        self.outmode = 'cosmo'
        self.pred_params = 1
        self.model_dir = model_dir    # where model weights are saved
        self.output_dir = output_dir  # where predictions and losses are saved
        
    def __repr__(self):
        return f"lr {self.learning_rate:.2e}; wd {self.weight_decay:.2e}; nl {self.n_layers}; hc {self.hidden_channels}"
    
    def name_model(self):
        return f"{self.study_name}_lr_{self.learning_rate:.2e}_wd_{self.weight_decay:.2e}_nl_{self.n_layers}_hc_{self.hidden_channels}"

    def model_path(self):
        return os.path.join(self.model_dir, self.name_model())

    def output_path(self, prefix, suffix=".npy"):
        return os.path.join(self.output_dir, f"{prefix}_{self.name_model()}{suffix}")


class EdgeModel(torch.nn.Module):
    def __init__(self, node_in, node_out, edge_in, edge_out, hid_channels, residuals=True, norm=False):
        super().__init__()

        self.residuals = residuals
        self.norm = norm

        layers = [torch.nn.Linear(node_in*2 + edge_in, hid_channels),
                  torch.nn.ReLU(),
                  torch.nn.Linear(hid_channels, edge_out)]
        
        if self.norm:  
            layers.append(torchg.nn.LayerNorm(edge_out))

        self.edge_mlp = torch.nn.Sequential(*layers)


    def forward(self, src, dest, edge_attr, u, batch):

        out = torch.cat([src, dest, edge_attr], dim=1)
        out = self.edge_mlp(out)
        if self.residuals:
            out = out + edge_attr
        return out

class NodeModel(torch.nn.Module):
    def __init__(self, node_in, node_out, edge_in, edge_out, hid_channels, residuals=True, norm=False):
        super().__init__()

        self.residuals = residuals
        self.norm = norm

        layers = [torch.nn.Linear(node_in + 3*edge_out + 1, hid_channels),
                  torch.nn.ReLU(),
                  torch.nn.Linear(hid_channels, node_out)]
        
        if self.norm:  
            layers.append(torchg.nn.LayerNorm(node_out))

        self.node_mlp = torch.nn.Sequential(*layers)

    def forward(self, x, edge_index, edge_attr, u, batch):
        row, col = edge_index
        out = edge_attr

        # Multipooling layer
        out1 = scatter(out, col, dim=0, dim_size=x.size(0), reduce='sum')
        out2 = scatter(out, col, dim=0, dim_size=x.size(0), reduce='max')
        out3 = scatter(out, col, dim=0, dim_size=x.size(0), reduce='mean')
        out = torch.cat([x, out1, out2, out3, u[batch]], dim=1)

        out = self.node_mlp(out)
        if self.residuals:
            out = out + x
        return out

class GNN(torch.nn.Module):
    def __init__(self, node_features, n_layers, hidden_channels, dim_out, only_positions, residuals=True):
        super().__init__()

        self.n_layers = n_layers
        self.dim_out = dim_out
        self.only_positions = only_positions

        # Number of input node features (0 if only_positions is used)
        node_in = node_features
        # Input edge features
        edge_in = 3
        node_out = hidden_channels
        edge_out = hidden_channels
        hid_channels = hidden_channels
        
        layers = []

        # Encoder graph block
        inlayer = torchg.nn.MetaLayer(node_model=NodeModel(node_in, node_out, edge_in, edge_out, hid_channels, residuals=False),
                                      edge_model=EdgeModel(node_in, node_out, edge_in, edge_out, hid_channels, residuals=False))

        layers.append(inlayer)

        # Change input node and edge feature sizes
        node_in = node_out
        edge_in = edge_out

        # Hidden graph blocks
        for i in range(n_layers-1):

            lay = torchg.nn.MetaLayer(node_model=NodeModel(node_in, node_out, edge_in, edge_out, hid_channels, residuals=residuals),
                                      edge_model=EdgeModel(node_in, node_out, edge_in, edge_out, hid_channels, residuals=residuals))
            layers.append(lay)

        self.layers = torch.nn.ModuleList(layers)

        # Final aggregation layer
        self.outlayer = torch.nn.Sequential(torch.nn.Linear(3*node_out+1, hid_channels),
                              torch.nn.ReLU(),
                              torch.nn.Linear(hid_channels, hid_channels),
                              torch.nn.ReLU(),
                              torch.nn.Linear(hid_channels, hid_channels),
                              torch.nn.ReLU(),
                              torch.nn.Linear(hid_channels, self.dim_out))

    def forward(self, data):

        h, edge_index, edge_attr, u, batch = data.x, data.edge_index, data.edge_attr, data.u, data.batch

        # Message passing layers
        for layer in self.layers:
            h, edge_attr, _ = layer(h, edge_index, edge_attr, u, data.batch)

        # Multipooling layer
        addpool = torchg.nn.global_add_pool(h, batch)
        meanpool = torchg.nn.global_mean_pool(h, batch)
        maxpool = torchg.nn.global_max_pool(h, batch)
    
        out = torch.cat([addpool,meanpool,maxpool,u], dim=1)

        # Final linear layer
        out = self.outlayer(out)

        return out

def train_model(model, train_loader, valid_loader, hparams, device):
    """
    This is the main loop for training the GNN. For each epoch, the GNN is given data from the training set to update its parameters and is then tested on the validation set to see if the model has improved.
    If the model has improved, the GNN is saved in a file which can be reloaded later.
    
    Inputs
     - model - the instantiated and untrained GNN
     - train_loader - a pytorch_geometric DataLoader object containing the training dataset
     - valid_loader - a pytorch_geometric DataLoader object containing the validation dataset
     - hparams - a Hyperparameters object containing the hyperparameters to be used in this training session
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=hparams.learning_rate, weight_decay=hparams.weight_decay)
    scheduler = torch.optim.lr_scheduler.CyclicLR(optimizer, base_lr=hparams.learning_rate, max_lr=1.e-3, cycle_momentum=False, step_size_up=500)
    
    train_losses, valid_losses = [], []
    valid_loss_min, err_min = 1000., 1000.
    
    for epoch in range(1, hparams.n_epochs+1):
        train_loss = train(train_loader, model, hparams, optimizer, scheduler, device)
        valid_loss, err = test(valid_loader, model, hparams, device)
        train_losses.append(train_loss)
        valid_losses.append(valid_loss)

        # Save model if it has improved
        if valid_loss <= valid_loss_min:
            torch.save(model.state_dict(), hparams.model_path())
            valid_loss_min = valid_loss
            err_min = err
            print(f"Epoch {epoch:03d} Train loss {train_loss:.2e} Valid loss {valid_loss:.2e} Error: {err:.2e} (B)")
        else:
            print(f"Epoch {epoch:03d} Train loss {train_loss:.2e} Valid loss {valid_loss:.2e} Error: {err:.2e}")
            
    return train_losses, valid_losses

def train(loader, model, hparams, optimizer, scheduler, device):
    """
    This function loops over all data in the training dataset, calculates the loss, and updates the GNN parameters appropriately.
    
    Inputs
     - loader - a pytorch_geometric DataLoader object containing the training dataset
     - model - the partially trained GNN object
     - hparams - a Hyperparameters object containing the hyperparameters to be used in this training session
     - optimizer - the pytorch optimizer used to update the GNN
     - scheduler - the pytorch scheduler used to vary the training rates / momentum
     
    Returns
     - loss - the average log loss from this epoch
    """
    model.train()

    loss_tot = 0
    
    for data in loader:  # Iterate in batches over the training dataset.

        data.to(device)
        optimizer.zero_grad()  # Clear gradients.
        out = model(data)  # Perform a single forward pass.
        
        y_out, err_out = out[:,:hparams.pred_params], out[:,hparams.pred_params:2*hparams.pred_params]     # Take mean and standard deviation of the output
        
        # Compute loss as sum of two terms for likelihood-free inference
        loss_mse = torch.mean(torch.sum((y_out - data.y)**2., axis=1) , axis=0)
        loss_lfi = torch.mean(torch.sum(((y_out - data.y)**2. - err_out**2.)**2., axis=1) , axis=0)
        loss = torch.log(loss_mse) + torch.log(loss_lfi)

        loss.backward()  # Derive gradients.
        optimizer.step()  # Update parameters based on gradients.
        scheduler.step()
        loss_tot += loss.item()

    return loss_tot/len(loader)

def test(loader, model, hparams, device):
    """
    This function loops over all data in the given (validation or testing) dataset and calculates the loss. 
    The parameters of the model are not updated in this function.
    
    Inputs
     - loader - a pytorch_geometric DataLoader object containing the validation or testing dataset
     - model - the partially trained GNN object
     - hparams - a Hyperparameters object containing the hyperparameters to be used in this training session
     
    Returns
     - loss - the average log loss from this epoch
     - errs - the average absolute error from the GNN predictions
    """
    model.eval()

    trueparams = np.zeros((0,hparams.pred_params))
    outparams = np.zeros((0,hparams.pred_params))
    outerrparams = np.zeros((0,hparams.pred_params))

    errs = []
    loss_tot = 0
    for data in loader:  # Iterate in batches over the training/test dataset.
        with torch.no_grad():

            data.to(device)
            out = model(data)  # Perform a single forward pass.

            # If cosmo parameters are predicted, perform likelihood-free inference to predict also the standard deviation
            y_out, err_out = out[:,:hparams.pred_params], out[:,hparams.pred_params:2*hparams.pred_params]     # Take mean and standard deviation of the output
            
            # Compute loss as sum of two terms for likelihood-free inference
            loss_mse = torch.mean(torch.sum((y_out - data.y)**2., axis=1) , axis=0)
            loss_lfi = torch.mean(torch.sum(((y_out - data.y)**2. - err_out**2.)**2., axis=1) , axis=0)
            loss = torch.log(loss_mse) + torch.log(loss_lfi)

            err = (y_out - data.y)#/data.y
            errs.append( np.abs(err.detach().cpu().numpy()).mean() )
            loss_tot += loss.item()

            # Append true values and predictions
            trueparams = np.append(trueparams, data.y.detach().cpu().numpy(), 0)
            outparams = np.append(outparams, y_out.detach().cpu().numpy(), 0)
            outerrparams  = np.append(outerrparams, err_out.detach().cpu().numpy(), 0)
                
    
    # Save true values and predictions
    np.save(hparams.output_path("trues"), trueparams)
    np.save(hparams.output_path("outputs"), outparams)
    np.save(hparams.output_path("errors"), outerrparams)

    return loss_tot/len(loader), np.array(errs).mean(axis=0)
