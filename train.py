import os
import warnings
import numpy as np
import pandas as pd
from collections import deque
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, \
    accuracy_score, average_precision_score, matthews_corrcoef

from datasets import build_loader
from model_fix import Model, bulid_loss
from utils import NoamLR


class HTMANet():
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
            use_atom_bond_readout=True,
            use_gate=True
        )

        return model.to(self.device)
    
    def save_best_checkpoint(self, epoch, model, best_auc, best_epoch, optimizer, lr_scheduler, fold=None):

        save_state = {
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'lr_scheduler': lr_scheduler.state_dict(),
            'best_auc': best_auc,
            'best_epoch': best_epoch,
            'epoch': epoch
        }

        ckpt_dir = os.path.join(self.result_path, self.dataset)
        if not os.path.exists(ckpt_dir):
            os.makedirs(ckpt_dir)

        if fold is not None:
            file_name = f"best_ckpt_fold_{fold}.pth"
        else:
            file_name = f"best_ckpt_{self.split_type}_{self.seed}.pth"
        save_path = os.path.join(ckpt_dir, file_name)

        torch.save(save_state, save_path)

    def load_best_result(self, model, fold=None):
        if fold is not None:
            file_name = f"best_ckpt_fold_{fold}.pth"
        else:
            file_name = f"best_ckpt_{self.split_type}_{self.seed}.pth"
        checkpoint_path = os.path.join(self.result_path, self.dataset, file_name)

        if os.path.exists(checkpoint_path):
            print(f"Loading best model from {checkpoint_path}")
            ckpt = torch.load(checkpoint_path, map_location='cpu')

            model_state_dict = model.state_dict()

            filtered_ckpt = {}
            for key, value in ckpt['model'].items():
                if key in model_state_dict:
                    filtered_ckpt[key] = value
                else:
                    print(f"Skipping key '{key}' in checkpoint as it does not exist in current model")

            for key in model_state_dict:
                if key not in filtered_ckpt:
                    print(f"Key '{key}' not found in checkpoint, using current model value")
                    filtered_ckpt[key] = model_state_dict[key]

            model.load_state_dict(filtered_ckpt, strict=False)

            best_epoch = ckpt.get('epoch', 0)
            best_score = ckpt.get('best_score', 0)
            print(f"Loaded best model from epoch {best_epoch} with score {best_score:.4f}")
            return model, best_epoch
        else:
            print(f"No best model found at {checkpoint_path}")
            return model, 0
        

    def train_one_epoch(self, model, criterion, trainloader, optimizer, lr_scheduler, epoch=None):
        model.train()
        y_true_dict = []
        y_pred_dict = []
        y_prob_dict = []

        all_atom_edge=[]
        all_hidden_feature=[]

        total_loss = 0
        num_batches = 0

        for data in trainloader:
            data = data.to(self.device)
            output, atom_edge_feature, hidden_feature = model(data)

            y_pred = output[:]
            y_label = data.y.squeeze()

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

            y_true_dict.extend(true)
            y_pred_dict.extend(pred)
            y_prob_dict.extend(prob)

            optimizer.zero_grad()
            batch_loss.backward()
            optimizer.step()

            if isinstance(lr_scheduler, NoamLR):
                lr_scheduler.step()

            total_loss += batch_loss.item()
            num_batches += 1

            atom_edge_feature=atom_edge_feature[valid_idx]
            hidden_feature=hidden_feature[valid_idx]
            all_atom_edge.append(atom_edge_feature.cpu())
            all_hidden_feature.append(hidden_feature.cpu())

        metric_results = {
            'auc': [],
            'precision': [],
            'recall': [],
            'f1': [],
            'accuracy': [],
            'mcc': [],
            'pr_auc': []
        }

        true = np.array(y_true_dict)
        pred = np.array(y_pred_dict)
        prob = np.array(y_prob_dict)

        # save hidden feature
        # atom_edge_feature=torch.cat(all_atom_edge, dim=0).detach().numpy()
        # out_feature=torch.cat(all_hidden_feature, dim=0).detach().numpy()
        # df1=pd.DataFrame(atom_edge_feature)
        # df1.index = true
        # df1.to_csv(f"pca/{self.dataset}_atom_edge_feature.csv", index=True)
        # df2=pd.DataFrame(out_feature)
        # df2.index = true
        # df2.to_csv(f"pca/{self.dataset}_molecule_hidden_atten_embedding.csv", index=True)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                if len(np.unique(true)) > 1:
                    metric_results['auc'].append(roc_auc_score(true, prob))
                else:
                    metric_results['auc'].append(np.nan)

                metric_results['precision'].append(precision_score(true, pred, zero_division=0))
                metric_results['recall'].append(recall_score(true, pred, zero_division=0))
                metric_results['f1'].append(f1_score(true, pred, zero_division=0))
                metric_results['accuracy'].append(accuracy_score(true, pred))
                metric_results['pr_auc'].append(average_precision_score(true, prob))
                metric_results['mcc'].append(matthews_corrcoef(true,pred))

            except Exception as e:
                print(f"Metric calculation error")
                for metric in metric_results:
                    metric_results[metric].append(np.nan)

        avg_metrics = {}
        for metric in metric_results:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                avg_metrics[metric] = np.nanmean(metric_results[metric])

        trn_loss = (total_loss / num_batches if num_batches>0 else np.nan)

        return trn_loss, avg_metrics


    @torch.no_grad()
    def validate(self, model, criterion, dataloader):
        model.eval()
        losses = []
        y_true_dict = []
        y_pred_dict = []
        y_prob_dict = []

        all_atom_edge=[]
        all_hidden_feature=[]

        for data in dataloader:
            data = data.to(self.device)
            output, atom_edge_feature, hidden_feature = model(data)

            loss = 0
            y_pred = output[:]
            y_label = data.y[:].squeeze()

            valid_idx = ((y_label == 0) | (y_label == 1)).nonzero().squeeze()
            if valid_idx.numel() == 0:
                continue
            if valid_idx.dim() == 0:
                valid_idx = valid_idx.unsqueeze(0)

            y_pred = y_pred[valid_idx]
            y_label = y_label[valid_idx]
            loss += criterion(y_pred, y_label)

            prob_tensor = F.softmax(y_pred.detach().cpu(), dim=-1)[:, 1]
            prob = prob_tensor.tolist()
            pred = (prob_tensor > 0.5).int().tolist()
            true = y_label.cpu().tolist()

            y_true_dict.extend(true)
            y_pred_dict.extend(pred)
            y_prob_dict.extend(prob)

            losses.append(loss.item())

            atom_edge_feature=atom_edge_feature[valid_idx]
            hidden_feature=hidden_feature[valid_idx]
            all_atom_edge.append(atom_edge_feature.cpu())
            all_hidden_feature.append(hidden_feature.cpu())

        metric_results = {
            'auc': [],
            'precision': [],
            'recall': [],
            'f1': [],
            'accuracy': [],
            'mcc': [],
            'pr_auc': []
        }

        true = np.array(y_true_dict)
        pred = np.array(y_pred_dict)
        prob = np.array(y_prob_dict)

        # save hidden feature
        #atom_edge_feature=torch.cat(all_atom_edge, dim=0)
        #out_feature=torch.cat(all_hidden_feature, dim=0)
        #df1=pd.DataFrame(atom_edge_feature.numpy())
        #df1.index = true
        #df1.to_csv(f"{self.dataset}_atom_edge_feature.csv", index=True)
        #df2=pd.DataFrame(out_feature.numpy())
        #df2.index = true
        #df2.to_csv(f"{self.dataset}_molecule_hidden_no_atten_embedding.csv", index=True)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                if len(np.unique(true)) > 1:
                    metric_results['auc'].append(roc_auc_score(true, prob))
                else:
                    metric_results['auc'].append(np.nan)

                metric_results['precision'].append(precision_score(true, pred, zero_division=0))
                metric_results['recall'].append(recall_score(true, pred, zero_division=0))
                metric_results['f1'].append(f1_score(true, pred, zero_division=0))
                metric_results['accuracy'].append(accuracy_score(true, pred))
                metric_results['pr_auc'].append(average_precision_score(true, prob))
                metric_results['mcc'].append(matthews_corrcoef(true,pred))

            except Exception as e:
                print("Metric calculation error")
                for metric in metric_results:
                    metric_results[metric].append(np.nan)

        avg_metrics = {}
        for metric in metric_results:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                avg_metrics[metric] = np.nanmean(metric_results[metric])

        val_loss = np.mean(losses) if losses else np.nan

        return val_loss, avg_metrics, true, pred, prob


    def train(self, epochs):
        train_loader, val_loader, test_loader, weights = build_loader(
            self.batch, self.split_type, self.path, self.dataset, self.seed)
        
        model = self.init_model()
        optimizer = torch.optim.Adam(
            model.parameters(), lr=1e-3, weight_decay=1e-5,
        )
        n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"number of params: {n_parameters}")

        lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min', 
            factor=0.5,
            patience=8,
            min_lr=1e-6,
            threshold=1e-3,
            threshold_mode='abs'
        )

        if weights is not None:
            criterion = bulid_loss(weight=torch.Tensor(weights).to(self.device))
        else:
            criterion = bulid_loss()

        best_epoch, best_score = 0, 0
        print("Start training")
        early_stop_cnt = 0
        for epoch in range(1, epochs+1):
            trn_loss, trn_metrics = self.train_one_epoch(model, criterion, train_loader,
                                                optimizer, lr_scheduler, epoch)
            val_loss, val_metrics, _, _, _ = self.validate(model, criterion, val_loader)
            test_loss, test_metrics, _, _, _ = self.validate(model, criterion, test_loader)
                
            if not isinstance(lr_scheduler, NoamLR):
                lr_scheduler.step(val_loss)

            if epoch % 5 == 0 or epoch == epochs - 1:
                lr_cur = lr_scheduler.optimizer.param_groups[0]['lr']
                print(f'Epoch:{epoch} Train Loss:{trn_loss:.6f} LR:{lr_cur:.6f}')
            else:
                print(f'Epoch:{epoch} Train Loss:{trn_loss:.6f}')
            print(f'Epoch:{epoch} Val Loss:{val_loss:.6f}')
            print(f'Epoch:{epoch} Test Loss:{test_loss:.6f}')

            print('train matrix:', trn_metrics)
            print('val matrix:', val_metrics)
            print('test matrix:', test_metrics)

            if val_metrics['auc'] > best_score:
                best_score = val_metrics['auc']
                best_epoch = epoch
                self.save_best_checkpoint(epoch, model, best_score, best_epoch, optimizer, lr_scheduler)
                early_stop_cnt = 0
            else:
                early_stop_cnt += 1

            if early_stop_cnt > 10 > 0:
                print('Early stop triggered!')
                break

        print('best epoch:', best_epoch)
        model, best_epoch = self.load_best_result(model)
        _, tr_metrics_, true, pred, prob = self.validate(model, criterion, train_loader)
        _, val_metrics_, true, pred, prob = self.validate(model, criterion, val_loader)
        _, te_metrics_, true, pred, prob = self.validate(model, criterion, test_loader)
        print('best test result:', te_metrics_)

        results = {
            "train": tr_metrics_,
            "valid": val_metrics_,
            "test": te_metrics_
        }
        df = pd.DataFrame(results).T
        df.to_csv(
            f"{self.result_path}/{self.dataset}/best_results_{self.split_type}_seed_{self.seed}.csv",
            index=True
        )

        label_result_df = pd.DataFrame({
            "true": true,
            "prob": prob
        })
        label_result_df.to_csv(
            f"{self.result_path}/{self.dataset}/pred_label_{self.split_type}_seed_{self.seed}.csv",
            index=False
        )


if __name__ == "__main__":
    # split_type: scaffold or random
    for i in range(6,8,1):
        tox = HTMANet(batch=16, split_type='random', dataset='mammal', data_path='dataset/mammal',
                result_path='result', seed=i, device='cuda:1')
        tox.train(epochs=100)
