import os
from random import Random
import torch
from torch_geometric.data import DataLoader

from dataset_utils import MolDataset, scaffold_split


def load_dataset_random(path, dataset, seed):
    save_path = path + '/processed/train_valid_test_{}_seed_{}.ckpt'.format(dataset, seed)

    if os.path.isfile(save_path):
        trn, val, test = torch.load(save_path, weights_only=False)
        return trn, val, test

    pyg_dataset = MolDataset(root=path, dataset=dataset, transform=None, pre_transform=None, pre_filter=None)
    del pyg_dataset.data.smiles

    random = Random(seed)
    indices = list(range(len(pyg_dataset)))
    random.seed(seed)
    random.shuffle(indices)

    # split train:val:test
    train_size = int(0.9 * len(pyg_dataset))
    val_size = int(0.05 * len(pyg_dataset))
    test_size = len(pyg_dataset) - train_size - val_size

    trn_id, val_id, test_id = indices[:train_size], \
        indices[train_size:(train_size + val_size)], \
        indices[(train_size + val_size):]

    trn = pyg_dataset[torch.LongTensor(trn_id)]
    val = pyg_dataset[torch.LongTensor(val_id)]
    test = pyg_dataset[torch.LongTensor(test_id)]

    weights = []
    # y = pyg_dataset.data.y[:]
    y = trn.y[:]
    valid_mask = (y == 0) | (y == 1)
    valid_y = y[valid_mask]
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
    return load_dataset_random(path, dataset, seed)


def load_dataset_scaffold(path, dataset, seed):

    save_path = path + '/processed/train_valid_test_{}_seed_{}_scaffold.ckpt'.format(dataset, seed)

    if os.path.isfile(save_path):
        trn, val, test = torch.load(save_path)
        return trn, val, test

    pyg_dataset = MolDataset(root=path, dataset=dataset)

    trn_id, val_id, test_id, weights = scaffold_split(
        pyg_dataset, seed=seed)

    del pyg_dataset.data.smiles 

    trn = pyg_dataset[torch.LongTensor(trn_id)]
    val = pyg_dataset[torch.LongTensor(val_id)]
    test = pyg_dataset[torch.LongTensor(test_id)]
    trn.weights = weights 

    torch.save([trn, val, test], save_path)
    return load_dataset_scaffold(path, dataset, seed)


def build_dataset(split_type, path, dataset, seed):
    if split_type == 'random':
        train_dataset, valid_dataset, test_dataset = load_dataset_random(path, dataset, seed)
    elif split_type == 'scaffold':
        train_dataset, valid_dataset, test_dataset = load_dataset_scaffold(path, dataset, seed)
    else:
        raise Exception('Unknown dataset split type')

    return train_dataset, valid_dataset, test_dataset 

def build_loader(batch, split_type, path, dataset, seed):

    train_dataset, valid_dataset, test_dataset = build_dataset(split_type, path, dataset, seed)

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=batch,
        shuffle=True  
    )
    valid_dataloader = DataLoader(
        valid_dataset,
        batch_size=batch
    )
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=batch
    )

    weights = train_dataset.weights

    return train_dataloader, valid_dataloader, test_dataloader, weights