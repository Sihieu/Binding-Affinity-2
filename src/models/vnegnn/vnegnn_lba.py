import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.nn import MeanAggregation, SumAggregation

from src.models.vnegnn.vnegnn import EGNNLayer


class VNEGNN_LBA(nn.Module):
    """E(n)-equivariant Message Passing Network for Heterogeneous Protein-Ligand Graphs.

    Node feature dimensions (step 2):
      protein    : 14  (10 element + backbone + hydrophobic + polar + charged)
      ligand     : 11  (10 element + valence)
      global_node: 14  (zero-initialised, same dim as protein for concat consistency)
    Edge feature dimension:
      16  (RBF-encoded Euclidean distance, N_RBF=16, for 4 chemical edge types)
      0   (virtual global-node edges carry no edge_attr)
    """

    PROT_IN_DIM = 14
    LIG_IN_DIM  = 11

    def __init__(
        self,
        node_features: int,
        edge_features: int,
        hidden_features: int,
        out_features: int,
        num_layers: int,
        act: nn.Module,
        dropout: float = 0.1,
        node_aggr=SumAggregation,
        cord_aggr=MeanAggregation,
        update_coords: bool = True,
        residual: bool = True,
        norm_coords: bool = True,
        norm_coors_scale_init: float = 1e-2,
        norm_feats: bool = True,
        initialization_gain: float = 1,
        weight_share: bool = False,
    ):
        super().__init__()
        self.num_layers  = num_layers
        self.weight_share = weight_share

        # Step-2 input projections: richer feature dims
        self.input_mapping_prot = nn.Linear(self.PROT_IN_DIM, node_features)
        self.input_mapping_lig  = nn.Linear(self.LIG_IN_DIM,  node_features)

        layer_kwargs = dict(
            node_features=node_features,
            edge_features=edge_features,
            hidden_features=hidden_features,
            out_features=out_features,
            act=act,
            dropout=dropout,
            node_aggr=node_aggr,
            cord_aggr=cord_aggr,
            update_coords=update_coords,
            residual=residual,
            norm_coords=norm_coords,
            norm_coors_scale_init=norm_coors_scale_init,
            norm_feats=norm_feats,
            initialization_gain=initialization_gain,
        )

        if weight_share:
            self.shared_layer = self._make_layer(**layer_kwargs)
        else:
            self.layers = nn.ModuleList([
                self._make_layer(**layer_kwargs) for _ in range(num_layers)
            ])

        # MLP head: predict scalar Binding Affinity (pKd) from global node
        self.affinity_head = nn.Sequential(
            nn.Linear(out_features, hidden_features),
            nn.BatchNorm1d(hidden_features), # Mới thêm: Giúp ổn định dữ liệu
            nn.Dropout(dropout),
            act(),
            nn.Linear(hidden_features, 1),
        )

    @staticmethod
    def _make_layer(**kw):
        return nn.ModuleDict({
            'prot_to_prot':   EGNNLayer(**kw),
            'lig_to_lig':     EGNNLayer(**kw),
            'prot_to_lig':    EGNNLayer(**kw),
            'lig_to_prot':    EGNNLayer(**kw),
            'prot_to_global': EGNNLayer(**kw),
            'lig_to_global':  EGNNLayer(**kw),
            'global_to_prot': EGNNLayer(**kw),
            'global_to_lig':  EGNNLayer(**kw),
        })

    def forward(
        self,
        x_prot:   Tensor,
        pos_prot: Tensor,
        x_lig:    Tensor,
        pos_lig:  Tensor,
        x_global: Tensor,
        pos_global: Tensor,
        edges: dict,
    ):
        x_prot   = self.input_mapping_prot(x_prot)
        x_lig    = self.input_mapping_lig(x_lig)

        # Global node: ensure same hidden dim (it starts as zeros)
        if x_global.shape[-1] != x_prot.shape[-1]:
            x_global = torch.zeros(
                (x_global.shape[0], x_prot.shape[-1]), device=x_prot.device)

        for i in range(self.num_layers):
            layer = self.shared_layer if self.weight_share else self.layers[i]

            # 1. Intra-molecular (with RBF edge_attr)
            x_prot, pos_prot = layer['prot_to_prot'](
                x=(x_prot, x_prot), pos=(pos_prot, pos_prot),
                edge_index=edges['prot_prot'],
                edge_attr=edges.get('prot_prot_attr'),
            )
            x_lig, pos_lig = layer['lig_to_lig'](
                x=(x_lig, x_lig), pos=(pos_lig, pos_lig),
                edge_index=edges['lig_lig'],
                edge_attr=edges.get('lig_lig_attr'),
            )

            # 2. Inter-molecular (with RBF edge_attr)
            x_prot, pos_prot = layer['lig_to_prot'](
                x=(x_lig, x_prot), pos=(pos_lig, pos_prot),
                edge_index=edges['lig_prot'],
                edge_attr=edges.get('lig_prot_attr'),
            )
            x_lig, pos_lig = layer['prot_to_lig'](
                x=(x_prot, x_lig), pos=(pos_prot, pos_lig),
                edge_index=edges['prot_lig'],
                edge_attr=edges.get('prot_lig_attr'),
            )

            # 3. Aggregate to global node (no RBF — virtual edges)
            x_global, pos_global = layer['prot_to_global'](
                x=(x_prot, x_global), pos=(pos_prot, pos_global),
                edge_index=edges['prot_global'],
            )
            x_global, pos_global = layer['lig_to_global'](
                x=(x_lig, x_global), pos=(pos_lig, pos_global),
                edge_index=edges['lig_global'],
            )

            # 4. Broadcast from global node (no RBF — virtual edges)
            x_prot, pos_prot = layer['global_to_prot'](
                x=(x_global, x_prot), pos=(pos_global, pos_prot),
                edge_index=edges['global_prot'],
            )
            x_lig, pos_lig = layer['global_to_lig'](
                x=(x_global, x_lig), pos=(pos_global, pos_lig),
                edge_index=edges['global_lig'],
            )

        affinity = self.affinity_head(x_global)
        return affinity.squeeze(-1)
