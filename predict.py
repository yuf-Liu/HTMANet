import os
import torch
import pandas as pd
import numpy as np
import torch.nn.functional as F
from tqdm import tqdm
from rdkit import Chem
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from model_fix import Model
from dataset_utils import atom_attr, bond_attr


class MolData(Data):
    def __init__(self, x=None, edge_index=None, edge_attr=None, y=None, smiles=None):
        super().__init__(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            y=y
        )
        self.smiles = smiles


def mol2graph(mol):

    if mol is None:
        return None

    smiles = Chem.MolToSmiles(mol, isomericSmiles=True)

    node_attr = atom_attr(mol)
    edge_index, edge_attr = bond_attr(mol)
    data = MolData(
        x=torch.FloatTensor(node_attr),
        edge_index=torch.LongTensor(edge_index).t(),
        edge_attr=torch.FloatTensor(edge_attr),
        y=None,
        smiles=smiles
    )

    return data


def build_prediction_dataset(csv_path):

    df = pd.read_csv(csv_path)
    if "smiles" not in df.columns:
        raise ValueError(
            f"The 'smiles' column was not found in the CSV file."
            f"Current column:{list(df.columns)}"
        )

    data_list = []
    valid_indices = []

    for idx, smi in enumerate(tqdm(df["smiles"], desc="Processing molecules")):
        if pd.isna(smi):
            print(f"[Warning] Empty SMILES at row {idx}")
            continue
        smi = str(smi).strip()
        if len(smi) == 0:
            print(f"[Warning] Empty SMILES at row {idx}")
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            print(f"[Warning] Invalid SMILES at row {idx}: {smi}")
            continue

        data = mol2graph(mol)
        if data is None:
            print(f"[Warning] Failed to convert molecule at row {idx}: {smi}")
            continue

        data_list.append(data)
        valid_indices.append(idx)

    print(f"Successfully processed: "
          f"{len(data_list)} / {len(df)} molecules")

    return df, data_list, valid_indices


def load_model(checkpoint_path, device):

    model = Model(
            atom_dim=46,  # atom feature dim
            hidden_channels=64, 
            out_channels=2,
            edge_dim=10,  # edge feature dim
            num_layers=2,
            dropout=0.2,
            atten_head=4,
            f_att=True,
            r=8,
            use_atom_bond_readout=True,
            use_gate=True
            )

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    model_state_dict = checkpoint["model"]
    model.load_state_dict(model_state_dict, strict=True)
    model = model.to(device)
    model.eval()
    print(f"Successfully loaded model: {checkpoint_path}")

    return model


@torch.no_grad()
def predict(model, data_list, batch_size, device):

    loader = DataLoader(
        data_list,
        batch_size=batch_size,
        shuffle=False
    )

    all_probs = []
    all_preds = []

    for batch in tqdm(loader, desc="Predicting"):

        batch = batch.to(device)

        output, atom_edge_feature, hidden_feature = model(batch)
        y_pred = output
        prob = F.softmax(y_pred, dim=-1)[:, 1]
        pred = (prob > 0.5).long()

        all_probs.extend(prob.detach().cpu().numpy().tolist())
        all_preds.extend(pred.detach().cpu().numpy().tolist())

    return (np.array(all_preds), np.array(all_probs))


def main(input_csv, checkpoint_path, output_csv):

    batch_size = 64
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df, data_list, valid_indices = build_prediction_dataset(input_csv)

    if len(data_list) == 0:
        raise RuntimeError("There is no effective molecule that can be used for prediction.")

    model = load_model(checkpoint_path, device)
    pred_label, pred_prob = predict(
        model=model,
        data_list=data_list,
        batch_size=batch_size,
        device=device
    )

    df["pred_label"] = np.nan
    df["pred_prob"] = np.nan

    df.loc[valid_indices, "pred_label"] = pred_label
    df.loc[valid_indices, "pred_prob"] = pred_prob
    valid_mask = df["pred_label"].notna()

    df.loc[valid_mask, "pred_label"] = df.loc[valid_mask, "pred_label"].astype(int)
    df.to_csv(output_csv, index=False)

    print()
    print("=" * 60)
    print("Prediction finished!")
    print("=" * 60)
    print(f"Input : {input_csv}")
    print(f"Output: {output_csv}")
    print(f"Total molecules : {len(df)}")
    print(f"Valid molecules : {len(data_list)}")


if __name__ == "__main__":
    main(input_csv="dataset/fish/raw/fish_processed_only.csv", 
         checkpoint_path="result/fish/best_ckpt.pth", 
         output_csv="predict_ecotox.csv")
