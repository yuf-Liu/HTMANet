import torch
from torch_geometric.data import Data, InMemoryDataset  # PyG图数据结构
from tqdm import tqdm
import pandas as pd
import numpy as np
import random
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold  # 分子骨架处理
from collections import defaultdict


def onehot_encoding(x, allowable_set):

    if x not in allowable_set:
        raise Exception(f"input {x} not in allowable set{allowable_set}:")
    return [x == s for s in allowable_set]


def onehot_encoding_unk(x, allowable_set):

    if x not in allowable_set:
        x = allowable_set[-1]
    return [x == s for s in allowable_set]


def atom_attr(mol, explicit_H=False, use_chirality=True, pharmaco=True, scaffold=True):

    if pharmaco:
        mol = tag_pharmacophore(mol)
    if scaffold:
        mol = tag_scaffold(mol)

    feat = []
    for i, atom in enumerate(mol.GetAtoms()):
        results = onehot_encoding_unk(
            atom.GetSymbol(),
            ['B', 'C', 'N', 'O', 'F', 'Si', 'P', 'S', 'Cl', 'As', 'Se', 'Br', 'Te', 'I', 'At', 'other']
        ) + onehot_encoding_unk(
            atom.GetDegree(),
            [0, 1, 2, 3, 4, 5, 'other']
        ) + [
                      atom.GetFormalCharge(),
                      atom.GetNumRadicalElectrons()
                  ] + onehot_encoding_unk(
            atom.GetHybridization(), [
                Chem.rdchem.HybridizationType.SP,
                Chem.rdchem.HybridizationType.SP2,
                Chem.rdchem.HybridizationType.SP3,
                Chem.rdchem.HybridizationType.SP3D,
                Chem.rdchem.HybridizationType.SP3D2,
                'other'
            ]
        ) + [atom.GetIsAromatic()] 

        if not explicit_H:
            results = results + onehot_encoding_unk(atom.GetTotalNumHs(), [0, 1, 2, 3, 4])

        if use_chirality:
            try:
                # Molecular Chiral Characteristics
                results = results + onehot_encoding_unk(
                    atom.GetProp('_CIPCode'), ['R', 'S']) + [atom.HasProp('_ChiralityPossible')]
            except:
                results = results + [0, 0] + [atom.HasProp('_ChiralityPossible')]

        if pharmaco:
            # Molecular Pharmacophore Characteristics
            results = results + [
                int(atom.GetProp('Hbond_donor')), 
                int(atom.GetProp('Hbond_acceptor')), 
                int(atom.GetProp('Basic')),
                int(atom.GetProp('Acid')),
                int(atom.GetProp('Halogen'))
            ]

        if scaffold:
            results = results + [int(atom.GetProp('Scaffold'))]

        feat.append(results)

    return np.array(feat)


def bond_attr(mol, use_chirality=True):

    feat = []
    index = []
    n = mol.GetNumAtoms()

    for i in range(n):
        for j in range(n):
            if i != j:
                bond = mol.GetBondBetweenAtoms(i, j)
                if bond is not None:
                    # 键类型特征
                    bt = bond.GetBondType()
                    bond_feats = [
                        bt == Chem.rdchem.BondType.SINGLE, 
                        bt == Chem.rdchem.BondType.DOUBLE,
                        bt == Chem.rdchem.BondType.TRIPLE, 
                        bt == Chem.rdchem.BondType.AROMATIC, 
                        bond.GetIsConjugated(),
                        bond.IsInRing() 
                    ]

                    if use_chirality:
                        bond_feats = bond_feats + onehot_encoding_unk(
                            str(bond.GetStereo()),
                            ["STEREONONE", "STEREOANY", "STEREOZ", "STEREOE"])

                    feat.append(bond_feats)
                    index.append([i, j])

    return np.array(index), np.array(feat)


fun_smarts = {
    'Hbond_donor': '[$([N;!H0;v3,v4&+1]),$([O,S;H1;+0]),n&H1&+0]',
    'Hbond_acceptor': '[$([O,S;H1;v2;!$(*-*=[O,N,P,S])]),$([O,S;H0;v2]),$([O,S;-]),$([N;v3;!$(N-*=[O,N,P,S])]),n&X2&H0&+0,$([o,s;+0;!$([o,s]:n);!$([o,s]:c:n)])]',
    'Basic': '[#7;+,$([N;H2&+0][$([C,a]);!$([C,a](=O))]),$([N;H1&+0]([$([C,a]);!$([C,a](=O))])[$([C,a]);!$([C,a](=O))]),$([N;H0&+0]([C;!$(C(=O))])([C;!$(C(=O))])[C;!$(C(=O))]),$([n;X2;+0;-0])]',
    'Acid': '[C,S](=[O,S,P])-[O;H1,-1]',
    'Halogen': '[F,Cl,Br,I]'
}

FunQuery = dict([(pharmaco, Chem.MolFromSmarts(s)) for (pharmaco, s) in fun_smarts.items()])


def tag_pharmacophore(mol):

    for fungrp, qmol in FunQuery.items():
        matches = mol.GetSubstructMatches(qmol)
        match_idxes = []
        for mat in matches:
            match_idxes.extend(mat)

        for i, atom in enumerate(mol.GetAtoms()):
            tag = '1' if i in match_idxes else '0'
            atom.SetProp(fungrp, tag)
    return mol


def tag_scaffold(mol):

    core = MurckoScaffold.GetScaffoldForMol(mol)
    match_idxes = mol.GetSubstructMatch(core)

    for i, atom in enumerate(mol.GetAtoms()):
        tag = '1' if i in match_idxes else '0'
        atom.SetProp('Scaffold', tag)
    return mol


class MolData(Data):

    def __init__(self, fra_edge_index=None, fra_edge_attr=None, cluster_index=None, **kwargs):
        super(MolData, self).__init__(**kwargs)
        self.cluster_index = cluster_index
        self.fra_edge_index = fra_edge_index
        self.fra_edge_attr = fra_edge_attr

    def __inc__(self, key, value, *args, **kwargs):

        if key == 'cluster_index':
            return int(self.cluster_index.max()) + 1
        else:
            return super().__inc__(key, value, *args, **kwargs)


class MolDataset(InMemoryDataset):
    def __init__(self, root, dataset,
                 transform=None, pre_transform=None, pre_filter=None):

        self.dataset = dataset

        super(MolDataset, self).__init__(root, transform, pre_transform, pre_filter)
        self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)

    @property
    def raw_file_names(self):
        return ['{}.csv'.format(self.dataset)]

    @property
    def processed_file_names(self):
        return ['{}.pt'.format(self.dataset)]

    def process(self):
        df = pd.read_csv(self.raw_paths[0])
        smilesList = df.smiles.values

        remained_smiles = []
        canonical_smiles_list = []
        for smiles in smilesList:
            try:
                canonical_smiles_list.append(Chem.MolToSmiles(Chem.MolFromSmiles(smiles), isomericSmiles=True))
                remained_smiles.append(smiles)
            except:
                print(f'not successfully processed smiles: {smiles}')
                pass
        print(f'number of successfully processed smiles: {len(remained_smiles)}')

        df = df[df["smiles"].isin(remained_smiles)].reset_index()
        target = df.iloc[:, -1]
        print(target.shape)
        smilesList = df.smiles.values
        data_list = []

        for i, smi in enumerate(tqdm(smilesList)):
            mol = Chem.MolFromSmiles(smi)
            data = self.mol2graph(mol)

            if data is not None:
                label = target[i].item()
                data.y = torch.LongTensor([label])
                data_list.append(data)

        if self.pre_filter is not None:
            data_list = [data for data in data_list if self.pre_filter(data)]
        if self.pre_transform is not None:
            data_list = [self.pre_transform(data) for data in data_list]

        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])

    def mol2graph(self, mol):

        smiles = Chem.MolToSmiles(mol)
        if mol is None:
            return None

        node_attr = atom_attr(mol) 
        edge_index, edge_attr = bond_attr(mol)

        data = MolData(
            x=torch.FloatTensor(node_attr),
            edge_index=torch.LongTensor(edge_index).t(),  
            edge_attr=torch.FloatTensor(edge_attr),  
            y=None,  
            smiles=smiles, 
        )
        return data


def generate_scaffold(mol, include_chirality=False):

    mol = Chem.MolFromSmiles(mol) if type(mol) == str else mol
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=include_chirality)
    return scaffold


def scaffold_to_smiles(smiles, use_indices=False):

    scaffolds = defaultdict(set)
    for i, smi in enumerate(smiles):
        scaffold = generate_scaffold(smi)
        if use_indices:
            scaffolds[scaffold].add(i)
        else:
            scaffolds[scaffold].add(smi)
    return scaffolds


def scaffold_split(pyg_dataset, sizes=(0.8, 0.1, 0.1), balanced=True, seed=1):

    assert sum(sizes) == 1  

    print('generating scaffold......')
    num = len(pyg_dataset)
    train_size, val_size, test_size = sizes[0] * num, sizes[1] * num, sizes[2] * num
    train_ids, val_ids, test_ids = [], [], []
    train_scaffold_count, val_scaffold_count, test_scaffold_count = 0, 0, 0

    scaffold_to_indices = scaffold_to_smiles(pyg_dataset.data.smiles, use_indices=True)

    random.seed(seed)

    if balanced:
        index_sets = list(scaffold_to_indices.values())
        big_index_sets = []
        small_index_sets = []

        for index_set in index_sets:
            if len(index_set) > val_size / 2 or len(index_set) > test_size / 2:
                big_index_sets.append(index_set)
            else:
                small_index_sets.append(index_set)

        random.shuffle(big_index_sets)
        random.shuffle(small_index_sets)
        index_sets = big_index_sets + small_index_sets
    else:
        index_sets = sorted(list(scaffold_to_indices.values()),
                            key=lambda index_set: len(index_set),
                            reverse=True)

    for index_set in index_sets:
        if len(train_ids) + len(index_set) <= train_size:
            train_ids += index_set
            train_scaffold_count += 1
        elif len(val_ids) + len(index_set) <= val_size:
            val_ids += index_set
            val_scaffold_count += 1
        else:
            test_ids += index_set
            test_scaffold_count += 1

    print(f'Total scaffolds = {len(scaffold_to_indices):,} | '
                f'train scaffolds = {train_scaffold_count:,} | '
                f'val scaffolds = {val_scaffold_count:,} | '
                f'test scaffolds = {test_scaffold_count:,}')

    print(f'Total smiles = {num:,} | '
                f'train smiles = {len(train_ids):,} | '
                f'val smiles = {len(val_ids):,} | '
                f'test smiles = {len(test_ids):,}')

    assert len(train_ids) + len(val_ids) + len(test_ids) == len(pyg_dataset)

    pos_len = (pyg_dataset.data.y[:].sum()).item()
    neg_len = len(pyg_dataset) - pos_len  # 负样本数
    weights = [
        (neg_len + pos_len) / neg_len,
        (neg_len + pos_len) / pos_len 
    ]

    return train_ids, val_ids, test_ids, weights

def scaffold_kfold_split(pyg_dataset, num_folds=10, balanced=True, seed=1):
    """
    基于 Murcko Scaffold 进行 10-Fold 骨架切分
    :param pyg_dataset: PyG 数据集对象
    :param num_folds: 折数，默认 10
    :param balanced: 是否开启大小骨架打乱平衡策略
    :param seed: 随机种子
    :return: folds (List[List[int]]), weights (List[float])
    """
    print('generating scaffold for 10-fold cross validation......')
    num = len(pyg_dataset)
    
    # 兼容 PyG 访问方式，获取 SMILES
    if hasattr(pyg_dataset, 'smiles'):
        smiles_list = pyg_dataset.smiles
    elif hasattr(pyg_dataset, 'data') and hasattr(pyg_dataset.data, 'smiles'):
        smiles_list = pyg_dataset.data.smiles
    else:
        smiles_list = [d.smiles for d in pyg_dataset]

    # 获取骨架到样本索引的映射
    scaffold_to_indices = scaffold_to_smiles(smiles_list, use_indices=True)

    random.seed(seed)
    target_fold_size = num / num_folds  # 每个 Fold 期望的分子数量

    if balanced:
        index_sets = list(scaffold_to_indices.values())
        big_index_sets = []
        small_index_sets = []

        # 将包含分子数较多的骨架与小骨架分离
        for index_set in index_sets:
            if len(index_set) > target_fold_size / 2:
                big_index_sets.append(index_set)
            else:
                small_index_sets.append(index_set)

        random.shuffle(big_index_sets)
        random.shuffle(small_index_sets)
        index_sets = big_index_sets + small_index_sets
    else:
        index_sets = sorted(list(scaffold_to_indices.values()),
                            key=lambda index_set: len(index_set),
                            reverse=True)

    # 创建 10 个桶用于存放 10 折的索引
    folds = [[] for _ in range(num_folds)]
    fold_sizes = [0] * num_folds

    # 贪心/轮询算法：每次将新的骨架集合放入当前总样本数最少的 Fold 桶中
    for index_set in index_sets:
        min_fold_idx = fold_sizes.index(min(fold_sizes))
        folds[min_fold_idx].extend(index_set)
        fold_sizes[min_fold_idx] += len(index_set)

    # 验证索引总数
    total_split_smiles = sum(len(f) for f in folds)
    assert total_split_smiles == num, f"Split error: {total_split_smiles} != {num}"

    print(f'Total scaffolds = {len(scaffold_to_indices):,} | Total smiles = {num:,}')
    for i, f in enumerate(folds):
        print(f'  - Fold {i+1}: {len(f):,} smiles')

    # 计算全数据集的 Class Weights
    # 兼容获取 labels 方式
    if hasattr(pyg_dataset, 'data') and hasattr(pyg_dataset.data, 'y'):
        y_all = pyg_dataset.data.y
    else:
        y_all = torch.tensor([d.y.item() for d in pyg_dataset])
        
    pos_len = (y_all > 0).sum().item()
    neg_len = num - pos_len
    weights = [
        (neg_len + pos_len) / neg_len,
        (neg_len + pos_len) / pos_len
    ]

    return folds