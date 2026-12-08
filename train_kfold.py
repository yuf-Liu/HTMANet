import os
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    roc_auc_score, precision_score, recall_score, f1_score,
    accuracy_score, average_precision_score, matthews_corrcoef
)

from datasets_kfold import build_kfold_loaders
from model_fix import Model, bulid_loss
from utils import NoamLR

class HTMANet:
    def __init__(self, batch, split_type, dataset, data_path, result_path, seed, device):
        self.batch = batch
        # random or scaffold
        self.split_type = split_type
        self.path = data_path
        self.dataset = dataset
        self.result_path = result_path
        self.seed = seed
        self.device = device

    def init_model(self):
        model = Model(
            atom_dim=46,
            hidden_channels=64,
            out_channels=2,
            edge_dim=10,
            num_layers=2,
            dropout=0.2,
            atten_head=4,
            f_att=True,
            r=8,
            use_atom_bond_readout=False,
            use_gate=False
        )

        return model.to(self.device)

    def train_one_epoch(self, model, criterion, trainloader, optimizer, lr_scheduler):
        model.train()
        y_true_list, y_pred_list, y_prob_list = [], [], []
        total_loss, num_batches = 0.0, 0

        for data in trainloader:
            data = data.to(self.device)
            output, _, _ = model(data)

            y_pred = output[:]
            y_label = data.y.squeeze()

            # 过滤无效标签
            valid_idx = ((y_label == 0) | (y_label == 1)).nonzero().squeeze()
            if valid_idx.numel() == 0:
                continue
            if valid_idx.dim() == 0:
                valid_idx = valid_idx.unsqueeze(0)

            y_pred = y_pred[valid_idx]
            y_label = y_label[valid_idx]

            batch_loss = criterion(y_pred, y_label)

            prob_tensor = F.softmax(y_pred.detach().cpu(), dim=-1)[:, 1]
            prob = prob_tensor.tolist()
            pred = (prob_tensor > 0.5).int().tolist()
            true = y_label.cpu().tolist()

            y_true_list.extend(true)
            y_pred_list.extend(pred)
            y_prob_list.extend(prob)

            optimizer.zero_grad()
            batch_loss.backward()
            optimizer.step()

            if isinstance(lr_scheduler, NoamLR):
                lr_scheduler.step()

            total_loss += batch_loss.item()
            num_batches += 1

        trn_loss = total_loss / num_batches if num_batches > 0 else np.nan
        trn_metrics = self._calculate_metrics(y_true_list, y_pred_list, y_prob_list)

        return trn_loss, trn_metrics

    @torch.no_grad()
    def validate(self, model, criterion, dataloader):
        model.eval()
        losses = []
        y_true_list, y_pred_list, y_prob_list = [], [], []

        for data in dataloader:
            data = data.to(self.device)
            output, _, _ = model(data)

            y_pred = output[:]
            y_label = data.y.squeeze()

            valid_idx = ((y_label == 0) | (y_label == 1)).nonzero().squeeze()
            if valid_idx.numel() == 0:
                continue
            if valid_idx.dim() == 0:
                valid_idx = valid_idx.unsqueeze(0)

            y_pred = y_pred[valid_idx]
            y_label = y_label[valid_idx]

            loss = criterion(y_pred, y_label)
            losses.append(loss.item())

            prob_tensor = F.softmax(y_pred.detach().cpu(), dim=-1)[:, 1]
            y_true_list.extend(y_label.cpu().tolist())
            y_pred_list.extend((prob_tensor > 0.5).int().tolist())
            y_prob_list.extend(prob_tensor.tolist())

        val_loss = np.mean(losses) if losses else np.nan
        val_metrics = self._calculate_metrics(y_true_list, y_pred_list, y_prob_list)

        return val_loss, val_metrics

    def _calculate_metrics(self, y_true, y_pred, y_prob):
        true = np.array(y_true)
        pred = np.array(y_pred)
        prob = np.array(y_prob)

        metrics = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                metrics['auc'] = roc_auc_score(true, prob) if len(np.unique(true)) > 1 else np.nan
                metrics['precision'] = precision_score(true, pred, zero_division=0)
                metrics['recall'] = recall_score(true, pred, zero_division=0)
                metrics['f1'] = f1_score(true, pred, zero_division=0)
                metrics['accuracy'] = accuracy_score(true, pred)
                metrics['pr_auc'] = average_precision_score(true, prob)
                metrics['mcc'] = matthews_corrcoef(true, pred)
            except Exception:
                for k in ['auc', 'precision', 'recall', 'f1', 'accuracy', 'pr_auc', 'mcc']:
                    metrics[k] = np.nan
        return metrics

    def run_10fold_cross_validation(self, max_epochs=200, num_folds=10, patience=15):

        all_fold_test_results = []
        
        print(f"================ Start {num_folds}-Fold Cross Validation ({self.split_type}) ================")

        for fold_idx in range(num_folds):
            print(f"\n>>>> Fold [{fold_idx + 1}/{num_folds}] <<<<")
            
            train_loader, val_loader, test_loader, weights = build_kfold_loaders(
                batch_size=self.batch,
                path=self.path,
                dataset=self.dataset,
                split_type=self.split_type,
                fold_idx=fold_idx,
                num_folds=num_folds,
                seed=self.seed
            )

            model = self.init_model()
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
            lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode='min', factor=0.5, patience=8, min_lr=1e-6, threshold=1e-4, threshold_mode='abs'
            )

            if weights is not None:
                criterion = bulid_loss(weight=torch.Tensor(weights).to(self.device))
            else:
                criterion = bulid_loss()

            best_val_auc = -1.0
            best_model_path = f"{self.result_path}/temp_best_model_fold_{fold_idx}.pt"
            early_stop_cnt = 0

            # 3. Epoch 训练循环
            for epoch in range(1, max_epochs + 1):
                trn_loss, trn_metrics = self.train_one_epoch(
                    model, criterion, train_loader, optimizer, lr_scheduler
                )
                
                val_loss, val_metrics = self.validate(model, criterion, val_loader)
                test_loss, test_metrics = self.validate(model, criterion, test_loader)

                if not isinstance(lr_scheduler, NoamLR):
                    lr_scheduler.step(val_loss)

                if val_metrics['auc'] > best_val_auc:
                    best_val_auc = val_metrics['auc']
                    torch.save(model.state_dict(), best_model_path)
                    early_stop_cnt = 0
                else:
                    early_stop_cnt += 1

                if epoch % 2 == 0:
                    print(f"Epoch {epoch:03d} | Trn Loss: {trn_loss:.4f} | Val Loss: {val_loss:.4f} | Val AUC: {val_metrics['auc']:.4f} | Test AUC: {test_metrics['auc']:.4f}")

                if early_stop_cnt >= patience:
                    print(f"Fold {fold_idx + 1} Early stopping triggered at epoch {epoch}")
                    break

            print(f"Evaluating Test Set for Fold {fold_idx + 1}...")
            model.load_state_dict(torch.load(best_model_path))
            test_loss, test_metrics = self.validate(model, criterion, test_loader)
            
            print(f"Fold {fold_idx + 1} Final Test AUC: {test_metrics['auc']:.4f} | Test F1: {test_metrics['f1']:.4f}")
            all_fold_test_results.append(test_metrics)

            if os.path.exists(best_model_path):
                os.remove(best_model_path)

        self._summarize_and_save_results(all_fold_test_results)

    def _summarize_and_save_results(self, all_fold_results):
        df_results = pd.DataFrame(all_fold_results)
        df_results.index = [f"Fold_{i+1}" for i in range(len(all_fold_results))]
        
        mean_series = df_results.mean()
        std_series = df_results.std()

        summary_df = pd.DataFrame({
            'Mean': mean_series,
            'Std': std_series
        })
        
        summary_df['Mean ± Std'] = summary_df.apply(lambda row: f"{row['Mean']:.4f} ± {row['Std']:.4f}", axis=1)

        save_dir = f"{self.result_path}/{self.dataset}"
        os.makedirs(save_dir, exist_ok=True)
        
        detailed_file = f"{save_dir}/10fold_detailed_per_fold_{self.split_type}_seed_{self.seed}.csv"
        df_results.to_csv(detailed_file, index_label="Fold")
        
        summary_file = f"{save_dir}/10fold_summary_{self.split_type}_seed_{self.seed}.csv"
        summary_df.to_csv(summary_file, index_label="Metric")

        print("\n================ 10-Fold Summary Results ================")
        print(summary_df['Mean ± Std'])
        print(f"\nDetailed per-fold results saved to: {detailed_file}")
        print(f"Summary results saved to: {summary_file}")

if __name__ == "__main__":
    # split_type: scaffold or random
    tox = HTMANet(batch=16, split_type='random', dataset='bbbp', data_path='dataset/bbbp',
                  result_path='result/', seed=1, device='cuda:1')
    tox.run_10fold_cross_validation(max_epochs=100, num_folds=10, patience=15)
