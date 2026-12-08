import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter
from torch.nn import Linear, Sequential
from torch_geometric.nn import MessagePassing, GlobalAttention, global_mean_pool, global_max_pool
from torch_geometric.utils import softmax, scatter
from torch_geometric.nn.inits import glorot


class NTNConv(MessagePassing):
    def __init__(self, in_channels, out_channels, slices, dropout, edge_dim=None, **kwargs):

        kwargs.setdefault('aggr', 'add')
        super(NTNConv, self).__init__(node_dim=0, **kwargs)

        assert out_channels % slices == 0, \
            "out_channels must be divisible by slices"

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.slices = slices
        self.dropout = dropout
        self.edge_dim = edge_dim

        self.weight_node = Parameter(torch.Tensor(in_channels, out_channels))

        if edge_dim is not None:
            self.weight_edge = Parameter(torch.Tensor(edge_dim, out_channels))
        else:
            self.register_parameter('weight_edge', None)

        self.bilinear = nn.Bilinear(out_channels, out_channels, slices,bias=False)

        if edge_dim is not None:
            self.linear = Linear(3 * out_channels, slices)
        else:
            self.linear = Linear(2 * out_channels, slices)

        if edge_dim is not None:
            self.message_lin = Linear(2 * out_channels, out_channels)
        else:
            self.message_lin = None

        self._alpha = None
        self.reset_parameters()

    def reset_parameters(self):
        glorot(self.weight_node)
        if self.weight_edge is not None:
            glorot(self.weight_edge)

        self.bilinear.reset_parameters()
        self.linear.reset_parameters()

        if self.message_lin is not None:
            self.message_lin.reset_parameters()

    def forward(self, x, edge_index, edge_attr=None, return_attention_weights=None):

        x = torch.matmul(x, self.weight_node)

        if self.weight_edge is not None:
            assert edge_attr is not None
            edge_attr = torch.matmul(edge_attr, self.weight_edge)

        out = self.propagate(edge_index, x=x, edge_attr=edge_attr)
        alpha = self._alpha
        self._alpha = None

        if isinstance(return_attention_weights, bool):
            assert alpha is not None
            return out, (edge_index, alpha)

        return out

    def message(self, x_i, x_j, edge_attr, index, ptr, size_i):

        # Bilinear atom interaction
        score = self.bilinear(x_i, x_j)
        # Atom-bond interaction
        if edge_attr is not None:
            vec = torch.cat([x_i, edge_attr, x_j], dim=-1)
        else:
            vec = torch.cat([x_i, x_j], dim=-1)

        block_score = self.linear(vec)
        scores = score + block_score
        alpha = torch.tanh(scores)
        # Save attention before dropout
        self._alpha = alpha
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)

        # Message construction
        if self.message_lin is not None:
            # Learnable atom-bond fusion
            msg = self.message_lin(torch.cat([x_j, edge_attr], dim=-1))
        elif edge_attr is not None:
            msg = torch.maximum(x_j, edge_attr)
        else:
            msg = x_j

        dim_split = (self.out_channels // self.slices)
        out = msg.reshape(-1, self.slices, dim_split)
        out = out * alpha.unsqueeze(-1)

        return out.reshape(-1, self.out_channels)

    def __repr__(self):
        return '{}({}, {}, slices={})'.format(
            self.__class__.__name__,
            self.in_channels,
            self.out_channels,
            self.slices
        )

class FeatureAttention(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()

        self.mlp = Sequential(
            Linear(
                channels,
                channels // reduction,
                bias=False
            ),
            nn.ReLU(inplace=True),
            Linear(
                channels // reduction,
                channels,
                bias=False
            )
        )

    def get_attention(self, x, batch):
        max_result = scatter(x, batch, dim=0, reduce='max')
        mean_result = scatter(x, batch, dim=0, reduce='mean')
        channel_att = torch.sigmoid(self.mlp(max_result + mean_result))

        return channel_att

    def forward(self, x, batch):
        channel_att = self.get_attention(x, batch)
        y = channel_att[batch]

        return x * y

class Model(torch.nn.Module):
    def __init__(self, atom_dim, hidden_channels, out_channels, edge_dim, num_layers, 
                 atten_head, dropout, f_att=False, r=4, use_atom_bond_readout=True, use_gate=True):

        super(Model, self).__init__()

        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        self.dropout = dropout
        self.f_att = f_att

        self.use_atom_bond_readout = use_atom_bond_readout
        self.use_gate = use_gate

        # Atom and bond encoders
        self.lin_a = Linear(atom_dim, hidden_channels)
        self.lin_b = Linear(edge_dim, hidden_channels)

        # NTNConv layers
        self.atom_convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        for _ in range(num_layers):
            conv = NTNConv(
                hidden_channels,
                hidden_channels,
                slices=atten_head,
                dropout=dropout,
                edge_dim=hidden_channels
                )
            self.atom_convs.append(conv)
            self.norms.append(nn.BatchNorm1d(hidden_channels))
        # Gated residual fusion
        self.lin_gate = Linear(3 * hidden_channels, hidden_channels)
        # Feature attention
        if self.f_att:
            self.feature_att = FeatureAttention(channels=hidden_channels, reduction=r)
        # Graph readout
        self.pools = nn.ModuleList()
        for _ in range(num_layers):
            self.pools.append(
                GlobalAttention(
                    gate_nn=nn.Sequential(
                        Linear(hidden_channels, hidden_channels // 2),
                        nn.ReLU(),
                        Linear(hidden_channels // 2, 1)
                    )
                )
            )
        # Original attention pooling representation
        self.original_head_dim = (hidden_channels * num_layers)

        graph_head_dim = (hidden_channels * num_layers)
        # Optional atom-bond readout
        if self.use_atom_bond_readout:
            head_in_dim = (graph_head_dim + 2 * hidden_channels)
        else:
            # self.ab_fusion = None
            head_in_dim = graph_head_dim

        self.out = Sequential(
            Linear(head_in_dim, hidden_channels),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(),
            nn.Dropout(p=self.dropout),
            Linear(hidden_channels, out_channels)
        )

    def forward(self, data):

        x = data.x
        edge_index = data.edge_index
        edge_attr = data.edge_attr
        batch = data.batch
        # 1. Atom and bond encoding
        x = F.relu(self.lin_a(x))
        edge_attr = F.relu(self.lin_b(edge_attr))
        # 2. Atom-bond molecular representation
        row = edge_index[0]
        edge_node = torch.zeros_like(x)
        edge_node.index_add_(0, row, edge_attr)

        atom_feature = x
        bond_feature = edge_node
        atom_pool = global_mean_pool(atom_feature, batch)
        bond_pool = global_mean_pool(bond_feature, batch)
        atom_edge_feature = torch.cat([atom_pool, bond_pool], dim=-1)
        # 3. NTNConv + gated residual + feature attention
        layer_outputs = []
        for i in range(self.num_layers):
            h = self.atom_convs[i](x, edge_index, edge_attr)
            h = self.norms[i](h)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
            beta = self.lin_gate(torch.cat([x, h, x - h], dim=-1)).sigmoid()
            if self.use_gate:
                x = (beta * x + (1.0 - beta) * h)
            else:
                x = h

            if self.f_att:
                x = self.feature_att(x, batch)

            # Original attention pooling
            att_pool = self.pools[i](x, batch)
            layer_outputs.append(att_pool)

        out = torch.cat(layer_outputs, dim=-1)
        original_out = F.dropout(out, p=self.dropout, training=self.training)
        graph_feature = original_out

        if self.use_atom_bond_readout:
            classification_feature = torch.cat(
                [graph_feature, atom_edge_feature], dim=-1)
        else:
            classification_feature = graph_feature

        logits = self.out(classification_feature)

        return (
            logits,
            atom_edge_feature,
            original_out
        )

    # ========================================================
    # Feature attention visualization
    # ========================================================
    def get_feature_attention_weights(self, data):

        if not self.f_att:

            return [], None

        self.eval()

        with torch.no_grad():
            x = data.x
            edge_index = data.edge_index
            edge_attr = data.edge_attr
            batch = data.batch
            x = F.relu(self.lin_a(x))
            edge_attr = F.relu(self.lin_b(edge_attr))
            attention_weights = []

            for i in range(self.num_layers):
                h = self.atom_convs[i](x, edge_index, edge_attr)
                h = self.norms[i](h)
                h = F.relu(h)
                h = F.dropout(h, p=self.dropout, training=self.training)
                beta = self.lin_gate(
                    torch.cat(
                        [x, h, x - h],
                        dim=-1
                    )
                ).sigmoid()

                x = (beta * x + (1.0 - beta) * h)
                att_scores = (self.feature_att.get_attention(x, batch))
                attention_weights.append({
                    'layer': i,
                    'scores': att_scores.cpu(),
                    'mean_score': att_scores.mean().item(),
                    'std_score': att_scores.std().item()
                })
                x = x * att_scores[batch]

            return attention_weights, x

def bulid_loss(weight=None):

    return nn.CrossEntropyLoss(
        weight=weight,
        reduction='mean'
    )


