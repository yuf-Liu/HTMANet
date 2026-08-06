import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.nn import Linear, Parameter, Sequential
from torch_geometric.nn import MessagePassing
from torch_geometric.nn import GlobalAttention
from torch_geometric.nn import global_mean_pool

from torch_scatter import scatter


# ============================================================
# NTN Graph Convolution
# ============================================================
class NTNConv(MessagePassing):

    def __init__(self,in_channels, out_channels, slices, dropout, edge_dim=None):

        super().__init__(aggr="add", node_dim=0)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.slices = slices
        self.dropout = dropout
        self.edge_dim = edge_dim

        self.weight_node = Parameter(torch.Tensor(in_channels, out_channels))

        if edge_dim:
            self.weight_edge = Parameter(torch.Tensor(edge_dim, out_channels))
        else:
            self.register_parameter("weight_edge", None)

        self.bilinear = nn.Bilinear(out_channels, out_channels, slices, bias=False)

        input_dim = (3*out_channels if edge_dim else 2*out_channels)
        self.linear = Linear(input_dim, slices)
        self.attention = None

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight_node)

        if self.weight_edge is not None:
            nn.init.xavier_uniform_(self.weight_edge)

        self.bilinear.reset_parameters()
        self.linear.reset_parameters()

    def forward(self, x, edge_index, edge_attr=None, return_attention_weights=False):

        x = x @ self.weight_node

        if self.weight_edge is not None:
            assert edge_attr is not None
            edge_attr = (edge_attr @ self.weight_edge)

        out = self.propagate(edge_index, x=x,edge_attr=edge_attr)

        if return_attention_weights:
            return out, (edge_index, self.attention)

        return out

    def message(self, x_i, x_j, edge_attr):

        bilinear_score = self.bilinear(x_i, x_j)

        if edge_attr is not None:
            feature = torch.cat([x_i, edge_attr, x_j], dim=-1)
        else:
            feature = torch.cat([x_i, x_j], dim=-1)

        block_score = self.linear(feature)

        alpha = torch.tanh(bilinear_score + block_score)
        self.attention = alpha
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)

        slice_dim = (self.out_channels // self.slices)

        if edge_attr is not None:
            msg = torch.max(x_j, edge_attr)
        else:
            msg = x_j
        msg = msg.reshape(-1, self.slices, slice_dim)
        msg = msg * alpha.unsqueeze(-1)

        return msg.reshape(-1,self.out_channels)


# ============================================================
# Feature Attention
# ============================================================
class FeatureAttention(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()

        self.mlp = Sequential(
            Linear(channels, channels//reduction, bias=False),
            nn.ReLU(inplace=True),
            Linear(channels//reduction, channels, bias=False)
        )

    def forward(self, x, batch):
        weight = self.compute_attention(x, batch)
        return x * weight

    def compute_attention(self, x, batch):

        max_feature = scatter(x, batch, dim=0, reduce="max")
        mean_feature = scatter(x, batch, dim=0, reduce="mean")

        weight = torch.sigmoid(
            self.mlp(max_feature + mean_feature)
        )

        return weight[batch]


# ============================================================
# Main Molecular Network
# ============================================================
class Model(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, edge_dim, 
                 num_layers, atten_head, dropout, f_att=False, reduction=4):

        super().__init__()

        self.num_layers = num_layers
        self.dropout = dropout
        self.f_att = f_att

        # input projection
        self.node_encoder = Linear(in_channels, hidden_channels)
        self.edge_encoder = Linear(edge_dim, hidden_channels)

        # graph convolution layers
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        for _ in range(num_layers):
            self.convs.append(
                NTNConv(
                    hidden_channels,
                    hidden_channels,
                    slices=atten_head,
                    dropout=dropout,
                    edge_dim=hidden_channels
                )
            )
            self.norms.append(nn.BatchNorm1d(hidden_channels))

        # residual gate
        self.gate = Linear(hidden_channels*3,hidden_channels)

        # feature attention
        if f_att:
            self.feature_attention = FeatureAttention(hidden_channels, reduction)

        # graph pooling
        self.poolers = nn.ModuleList(
            [GlobalAttention(gate_nn=Linear(hidden_channels, 1)) for _ in range(num_layers)]
        )

        self.predictor = Sequential(
            Linear(hidden_channels*num_layers, hidden_channels),
            nn.BatchNorm1d(hidden_channels),
            nn.SiLU(),
            nn.Dropout(dropout),
            Linear(hidden_channels, out_channels)
        )

    # --------------------------------------------------------
    # Encode input
    # --------------------------------------------------------
    def encode(self, data):
        x = F.relu(self.node_encoder(data.x))
        edge_attr = F.relu(self.edge_encoder(data.edge_attr))

        return x, edge_attr

    # --------------------------------------------------------
    # One GNN layer
    # --------------------------------------------------------
    def propagate_layer(self, x, edge_index, edge_attr, batch, layer):
        h = self.convs[layer](x, edge_index, edge_attr)
        h = self.norms[layer](h)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)

        beta = torch.sigmoid(
            self.gate(torch.cat([x, h, x-h], dim=-1))
        )

        x = beta*x + (1-beta)*h

        if self.f_att:
            x = self.feature_attention(x, batch)

        return x

    def forward(self,data):
        x, edge_attr = self.encode(data)

        batch = data.batch

        edge_node = torch.zeros_like(x)
        edge_node.index_add_(0, data.edge_index[0], edge_attr)

        atom_edge_feature = global_mean_pool(
            torch.cat([x, edge_node], dim=-1), batch
        )

        outputs=[]
        for i in range(self.num_layers):
            x = self.propagate_layer(x, data.edge_index, edge_attr, batch, i)
            outputs.append(self.poolers[i](x, batch))

        graph_feature = torch.cat(outputs, dim=-1)

        prediction = self.predictor(
            F.dropout(graph_feature, p=self.dropout, training=self.training)
        )

        return prediction, atom_edge_feature, graph_feature

    # --------------------------------------------------------
    # Feature attention extraction
    # --------------------------------------------------------
    def get_feature_attention_weights(self, data):

        self.eval()
        with torch.no_grad():
            x, edge_attr = self.encode(data)
            weights=[]

            for i in range(self.num_layers):
                x = self.propagate_layer(x, data.edge_index, edge_attr, data.batch, i)

                if self.f_att:
                    score = (self.feature_attention.compute_attention(x, data.batch))

                    weights.append(
                        {
                            "layer":i,
                            "scores":score.cpu(),
                            "mean":score.mean().item(),
                            "std":score.std().item()
                        }
                    )

            return weights, x


def bulid_loss(weight=None):

    loss = nn.CrossEntropyLoss(weight=weight, reduction='mean')

    return loss