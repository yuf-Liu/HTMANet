import os
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, \
    accuracy_score, average_precision_score, matthews_corrcoef

from datasets import build_loader
from model import Model, bulid_loss
from utils import NoamLR


class HiMTCAN:
    def __init__(self, batch, split_type, dataset, data_path, result_path, seed):

        self.batch = batch
        # random / scaffold
        self.split_type = split_type
        self.path = data_path
        self.dataset = dataset
        self.result_path = result_path
        self.seed = seed

        self.device = None

    def init_model(self):
        model = Model(
            in_channels=46,
            hidden_channels=64,
            out_channels=2,
            edge_dim=10,
            num_layers=2,
            dropout=0.2,
            atten_head=4,
            f_att=True,
            r=8
        )

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        model.to(self.device)

        return model

    def save_best_checkpoint(self, epoch, model, best_auc, best_epoch, optimizer, lr_scheduler, fold=None):

        save_state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "lr_scheduler": lr_scheduler.state_dict(),
            "best_auc": best_auc,
            "best_epoch": best_epoch,
            "epoch": epoch
        }

        ckpt_dir = os.path.join(self.result_path, self.dataset)
        os.makedirs(ckpt_dir, exist_ok=True)
        if fold is not None:
            filename = (f"best_ckpt_fold_{fold}.pth")
        else:
            filename = (f"best_ckpt_{self.split_type}_{self.seed}.pth")

        save_path = os.path.join(ckpt_dir, filename)
        torch.save(save_state, save_path)

        print(f"Saved checkpoint: {save_path}")


    def load_best_result(self, model, fold=None):
        if fold is not None:
            filename = (f"best_ckpt_fold_{fold}.pth")
        else:
            filename = (f"best_ckpt_{self.split_type}_{self.seed}.pth")

        path = os.path.join(self.result_path, self.dataset, filename)
        if not os.path.exists(path):
            print("No checkpoint found")
            return model,0

        print(f"Loading model: {path}")

        checkpoint = torch.load(path, map_location="cpu")

        model.load_state_dict(checkpoint["model"], strict=False)

        best_epoch = checkpoint.get("epoch", 0)
        best_auc = checkpoint.get("best_auc", 0)
        print(f"Best epoch:{best_epoch}, "
              f"AUC:{best_auc:.4f}")

        return model,best_epoch


    def filter_valid_data(self, output, label):
        valid_idx = ((label==0) | (label==1)).nonzero().squeeze()

        if valid_idx.numel()==0:
            return None
        if valid_idx.dim()==0:
            valid_idx = (valid_idx.unsqueeze(0))

        return output[valid_idx], label[valid_idx], valid_idx


    def process_batch(self, output, label):
        result = self.filter_valid_data(output, label)
        if result is None:
            return None

        output,label,idx = result
        prob_tensor = (F.softmax(output.detach().cpu(), dim=-1)[:,1])
        pred_tensor = (prob_tensor>0.5).int()

        return {
            "output": output,
            "label": label,
            "idx": idx,
            "true": label.cpu().tolist(),
            "pred": pred_tensor.tolist(),
            "prob": prob_tensor.tolist()
            }
    
    def calculate_metrics(self, true, pred, prob):

        metric_results = {
            "auc": [],
            "precision": [],
            "recall": [],
            "f1": [],
            "accuracy": [],
            "mcc": [],
            "pr_auc": []
        }
        true = np.asarray(true)
        pred = np.asarray(pred)
        prob = np.asarray(prob)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                # AUC
                if len(np.unique(true)) > 1:
                    metric_results["auc"].append(roc_auc_score(true, prob))
                else:
                    metric_results["auc"].append(np.nan)
                metric_results["precision"].append(
                    precision_score(true, pred, zero_division=0)
                )
                metric_results["recall"].append(
                    recall_score(true, pred, zero_division=0)
                )
                metric_results["f1"].append(
                    f1_score(true, pred, zero_division=0)
                )
                metric_results["accuracy"].append(
                    accuracy_score(true, pred)
                )
                metric_results["mcc"].append(
                    matthews_corrcoef(true, pred)
                )
                metric_results["pr_auc"].append(
                    average_precision_score(true, prob)
                )
            except Exception as e:
                print("Metric calculation error:", e)
                for k in metric_results:
                    metric_results[k].append(np.nan)

        avg_metrics = {}
        for k,v in metric_results.items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                avg_metrics[k] = np.nanmean(v)

        return avg_metrics

    def collect_feature(self, atom_feature, hidden_feature, idx):

        atom_feature = (atom_feature[idx].detach().cpu())
        hidden_feature = (hidden_feature[idx].detach().cpu())

        return atom_feature, hidden_feature

    def train_one_epoch(self, model, criterion, trainloader, optimizer, lr_scheduler, epoch=None):

        model.train()
        total_loss = 0
        num_batches = 0

        y_true_all = []
        y_pred_all = []
        y_prob_all = []

        all_atom_edge = []
        all_hidden_feature = []

        for data in trainloader:
            data = data.to(self.device)

            output, atom_edge_feature, hidden_feature = model(data)
            result = self.process_batch(output, data.y.squeeze())

            if result is None:
                continue

            batch_loss = criterion(result["output"], result["label"])

            optimizer.zero_grad()
            batch_loss.backward()
            optimizer.step()

            if isinstance(lr_scheduler, NoamLR):
                lr_scheduler.step()

            total_loss += batch_loss.item()
            num_batches += 1

            y_true_all.extend(result["true"])
            y_pred_all.extend(result["pred"])
            y_prob_all.extend(result["prob"])

            atom_feature, hidden = self.collect_feature(atom_edge_feature, hidden_feature, result["idx"])

            all_atom_edge.append(atom_feature)
            all_hidden_feature.append(hidden)

        avg_metrics = self.calculate_metrics(y_true_all, y_pred_all, y_prob_all)
        train_loss = (total_loss / num_batches if num_batches > 0 else np.nan)

        return train_loss, avg_metrics

    @torch.no_grad()
    def validate(self, model, criterion, dataloader):

        model.eval()
        losses=[]
        y_true_all=[]
        y_pred_all=[]
        y_prob_all=[]

        all_atom_edge=[]
        all_hidden_feature=[]

        for data in dataloader:
            data = data.to(self.device)

            output, atom_edge_feature, hidden_feature = model(data)

            result = self.process_batch(output, data.y.squeeze())
            if result is None:
                continue

            loss = criterion(result["output"], result["label"])
            losses.append(loss.item())

            y_true_all.extend(result["true"])
            y_pred_all.extend(result["pred"])
            y_prob_all.extend(result["prob"])

            atom_feature, hidden = self.collect_feature(
                atom_edge_feature, hidden_feature, result["idx"])
            all_atom_edge.append(atom_feature)
            all_hidden_feature.append(hidden)

        avg_metrics = self.calculate_metrics(y_true_all, y_pred_all, y_prob_all)

        val_loss = (np.mean(losses) if len(losses)>0 else np.nan)

        return val_loss, avg_metrics, np.asarray(y_true_all), np.asarray(y_pred_all), np.asarray(y_prob_all)

    def save_embedding(self, atom_features, hidden_features, labels, prefix="test"):
        save_dir = os.path.join(self.result_path, self.dataset, "embedding")
        os.makedirs(save_dir, exist_ok=True)

        if len(atom_features)>0:
            atom_features = torch.cat(atom_features, dim=0).numpy()
            hidden_features = torch.cat(hidden_features, dim=0).numpy()

            pd.DataFrame(atom_features).to_csv(
                os.path.join(save_dir, f"{prefix}_atom_edge_feature.csv"),
                index=False
            )
            pd.DataFrame(hidden_features).to_csv(
                os.path.join(save_dir, f"{prefix}_hidden_embedding.csv"),
                index=False
            )

        pd.DataFrame({"label":labels}).to_csv(
            os.path.join(save_dir, f"{prefix}_labels.csv"),
            index=False
        )

    def train(self, epochs):
        train_loader, val_loader, test_loader, weights = build_loader(
            self.batch, self.split_type, self.path, self.dataset, self.seed)

        model = self.init_model()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5 )

        n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"number of params: {n_parameters}")

        lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=8,
            min_lr=1e-6,
            threshold=1e-3,
            threshold_mode="abs"
        )

        if weights is not None:
            criterion = bulid_loss(weight=torch.Tensor(weights).to(self.device))
        else:
            criterion = bulid_loss()

        best_epoch = 0
        best_score = 0
        early_stop_cnt = 0

        print("Start training")

        for epoch in range(1, epochs+1):
            train_loss, train_metrics = self.train_one_epoch(
                model, criterion, train_loader, optimizer, lr_scheduler, epoch)
            val_loss, val_metrics, _, _, _ = self.validate(model, criterion, val_loader)
            test_loss, test_metrics, _, _, _ = self.validate(model, criterion, test_loader)

            if not isinstance(lr_scheduler, NoamLR):
                lr_scheduler.step(val_loss)

            lr = lr_scheduler.optimizer.param_groups[0]["lr"]

            print(f"\nEpoch {epoch}")
            print(f"Train Loss:{train_loss:.4f} "
                  f"LR:{lr:.6f}")
            print(f"Val Loss:{val_loss:.4f}")
            print("Train:", train_metrics)
            print("Val:", val_metrics)
            print("Test:", test_metrics)

            if val_metrics["auc"] > best_score:
                best_score = val_metrics["auc"]
                best_epoch = epoch
                self.save_best_checkpoint(epoch, model, best_score, best_epoch, optimizer, lr_scheduler)
                early_stop_cnt = 0
            else:
                early_stop_cnt += 1

            if early_stop_cnt > 15:
                print("Early stop triggered!")
                break

        print("\nBest epoch:",best_epoch)

        model, best_epoch = self.load_best_result(model)

        _, train_result, train_true, train_pred, train_prob = self.validate(model, criterion, train_loader)
        _, val_result, val_true, val_pred, val_prob = self.validate(model, criterion, val_loader)
        test_loss, test_result, test_true, test_pred, test_prob = self.validate(model, criterion, test_loader)

        print("Best test result:", test_result)
        result_df = pd.DataFrame(
            {
                "train":train_result,
                "valid":val_result,
                "test":test_result
            }
        ).T

        result_path=os.path.join(self.result_path, self.dataset)
        os.makedirs(result_path,exist_ok=True)

        result_df.to_csv(
            os.path.join(result_path,f"best_results_{self.split_type}_seed_{self.seed}.csv")
        )

        prediction_df = pd.DataFrame(
            {
                "true": test_true,
                "prob": test_prob,
                "pred": test_pred
            }
        )
        prediction_df.to_csv(
            os.path.join(result_path, f"pred_label_{self.split_type}_seed_{self.seed}.csv"),
            index=False
        )

        print("Training finished.")

        return model
    