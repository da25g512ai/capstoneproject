import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv
from torch_geometric.utils import to_dense_batch

from graph_dataset import NUM_RELATIONS


class QueryGuidedRGATRanker(nn.Module):
    def __init__(
        self,
        hidden_dim=256,
        num_layers=2,
        heads=4,
        rel_dim=32,
        dropout=0.20,
        scorer_type="cross_attention", 
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.scorer_type = scorer_type

        self.text_proj = nn.Sequential(
            nn.Linear(768, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.vis_proj = nn.Sequential(
            nn.Linear(1536, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.domain_emb = nn.Embedding(3, hidden_dim)
        self.mod_emb = nn.Embedding(3, hidden_dim) 
        self.pos_proj = nn.Linear(2, hidden_dim)
        self.struct_scale = nn.Parameter(torch.tensor(0.1))

        assert hidden_dim % heads == 0
        self.rel_emb = nn.Embedding(NUM_RELATIONS, rel_dim)
        self.rgat_layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            self.rgat_layers.append(
                GATv2Conv(
                    in_channels=hidden_dim,
                    out_channels=hidden_dim // heads,
                    heads=heads,
                    concat=True,
                    dropout=dropout,
                    edge_dim=rel_dim,
                    add_self_loops=True,
                    fill_value="mean",
                )
            )
            self.norms.append(nn.LayerNorm(hidden_dim))

        self.res_gate = nn.Linear(hidden_dim * 2, hidden_dim)
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)

        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        if scorer_type == "cross_attention":
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=hidden_dim,
                num_heads=heads,
                dropout=dropout,
                batch_first=True,
            )
            self.q_attn_norm = nn.LayerNorm(hidden_dim)
            self.scorer_mlp = nn.Sequential(
                nn.Linear(hidden_dim * 3, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1),
            )
            self.mlp_weight = nn.Parameter(torch.tensor(0.5))

    def forward(self, batch):
        device = batch.node_type.device
        total_nodes = batch.node_type.size(0)

        h = torch.zeros((total_nodes, self.hidden_dim), device=device, dtype=torch.float32)

        mask_t = (batch.node_type == 0)
        mask_v = (batch.node_type == 1)
        mask_q = (batch.node_type == 2)

        if mask_t.any():
            h[mask_t] = self.text_proj(batch.x_text.float()).to(h.dtype)
        if mask_v.any():
            h[mask_v] = self.vis_proj(batch.x_vis.float()).to(h.dtype)
        if mask_q.any():
            h[mask_q] = self.text_proj(batch.x_query.float()).to(h.dtype)
        h_sem = h

        node_dom = batch.domain_id[batch.batch]
        struct_bias = (
            self.domain_emb(node_dom)
            + self.mod_emb(batch.node_type)
            + self.pos_proj(batch.node_pos.float())
        )
        h_in = h_sem + self.struct_scale * struct_bias

        edge_attr = self.rel_emb(batch.edge_type)
        h_gnn = h_in
        for conv, norm in zip(self.rgat_layers, self.norms):
            h_msg = conv(h_gnn, batch.edge_index, edge_attr=edge_attr)
            h_gnn = norm(h_gnn + self.drop(F.gelu(h_msg)))

        gate = torch.sigmoid(self.res_gate(torch.cat([h_sem, h_gnn], dim=-1)))
        h_out = self.final_norm(gate * h_gnn + (1.0 - gate) * h_sem)

        cand_mask = ~mask_q
        cand_h = h_out[cand_mask]                
        cand_batch = batch.batch[cand_mask]      
        q_h = h_out[mask_q]                      

        scale = self.logit_scale.exp().clamp(max=40.0)

        if self.scorer_type == "cross_attention":
            c_dense, valid_mask = to_dense_batch(cand_h, cand_batch)
            q_attn_out, _ = self.cross_attn(
                query=q_h.unsqueeze(1),
                key=c_dense,
                value=c_dense,
                key_padding_mask=~valid_mask,
                need_weights=False,
            )
            q_tilde = self.q_attn_norm(q_h + self.drop(q_attn_out.squeeze(1)))
            q_per_cand = q_tilde[cand_batch]

            q_norm = F.normalize(q_per_cand, p=2, dim=-1)
            c_norm = F.normalize(cand_h, p=2, dim=-1)
            cos_score = (q_norm * c_norm).sum(dim=-1) * scale

            pair_feat = torch.cat([q_per_cand, cand_h, q_per_cand * cand_h], dim=-1)
            mlp_score = self.scorer_mlp(pair_feat).squeeze(-1)

            scores = cos_score + self.mlp_weight * mlp_score
        else:
            q_per_cand = q_h[cand_batch]
            q_norm = F.normalize(q_per_cand, p=2, dim=-1)
            c_norm = F.normalize(cand_h, p=2, dim=-1)
            scores = (q_norm * c_norm).sum(dim=-1) * scale

        return scores, cand_batch