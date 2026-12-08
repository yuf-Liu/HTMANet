import os
import numpy as np
import torch
from random import Random
from torch_geometric.data import DataLoader
import torch_geometric.transforms as T
from sklearn.model_selection import StratifiedKFold
from dataset_utils import MolDataset, scaffold_split, scaffold_kfold_split


def load_dataset_kfold(path, dataset, fold_idx, num_folds=10, split_type='random', seed=42):

    save_path = f"{path}/processed/kfold_{split_type}_{dataset}_seed_{seed}_fold_{fold_idx}.ckpt"

    if os.path.isfile(save_path):
        trn, val, test = torch.load(save_path, weights_only=False)
        return trn, val, test

    pyg_dataset = MolDataset(root=path, dataset=dataset, transform=None, pre_transform=None, pre_filter=None)
    # labels = pyg_dataset.data.y.numpy()
    labels = pyg_dataset.data.y.view(-1).cpu().numpy()

    if split_type == 'random':
        skf = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=seed)
        folds = [test_indices for _, test_indices in skf.split(np.zeros(len(labels)), labels)]

        test_id = folds[fold_idx].tolist()
        val_fold_idx = (fold_idx + 1) % num_folds
        val_id = folds[val_fold_idx].tolist()
        trn_id = [idx for i, fold in enumerate(folds) if i != fold_idx and i != val_fold_idx for idx in fold]

    elif split_type == 'scaffold':
        folds = scaffold_kfold_split(pyg_dataset, num_folds=num_folds, balanced=True, seed=seed)
        
        test_id = folds[fold_idx]                      
        val_id = folds[(fold_idx + 1) % num_folds]    
        
        trn_id = []
        for i in range(num_folds):
            if i != fold_idx and i != (fold_idx + 1) % num_folds:
                trn_id.extend(folds[i])
    else:
        raise ValueError("Unknown split_type")

    del pyg_dataset.data.smiles  
    trn = pyg_dataset[torch.LongTensor(trn_id)]
    val = pyg_dataset[torch.LongTensor(val_id)]
    test = pyg_dataset[torch.LongTensor(test_id)]

    trn_y = pyg_dataset.data.y[torch.LongTensor(trn_id)]
    valid_mask = (trn_y == 0) | (trn_y == 1)
    valid_y = trn_y[valid_mask]
    pos_len = valid_y.sum().item()
    neg_len = valid_y.numel() - pos_len

    if pos_len == 0 or neg_len == 0:
        weights = [1.0, 1.0]
    else:
        weights = [
            (pos_len + neg_len) / neg_len,
            (pos_len + neg_len) / pos_len
        ]
    trn.weights = weights

    torch.save([trn, val, test], save_path)
    return trn, val, test


def build_kfold_loaders(batch_size, path, dataset, split_type, fold_idx, num_folds=10, seed=42):
    trn_ds, val_ds, test_ds = load_dataset_kfold(
        path, dataset, fold_idx, num_folds=num_folds, split_type=split_type, seed=seed
    )

    trn_loader = DataLoader(trn_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    return trn_loader, val_loader, test_loader, trn_ds.weights