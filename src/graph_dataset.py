import os
import re
import json
import torch
import torch.nn.functional as F
from tqdm import tqdm
from torch_geometric.data import Data, InMemoryDataset

from feature_store import FeatureStore

GRAPH_ROOT = os.path.join("data", "graphs")


REL_SEQUENTIAL = 0  
REL_SPATIAL = 1      
REL_CROSS_EXPLICIT = 2  
REL_CROSS_KNN = 3       
REL_QUERY_CONTEXT = 4    
NUM_RELATIONS = 5

REF_PATTERN = re.compile(
    r"\b(?:(image)\s*(\d+)|(fig(?:ure)?\.?)\s*(\d+)|(tab(?:le)?\.?)\s*(\d+))\b",
    flags=re.IGNORECASE,
)


def _norm_vis_key(label):
    s = label.strip().lower()
    m = re.match(r"^(image|fig(?:ure)?\.?|tab(?:le)?\.?)\s*(\d+)$", s)
    if not m:
        return re.sub(r"\s+", "", s)
    prefix, num = m.group(1), m.group(2)
    if prefix.startswith("fig"):
        return f"figure{num}"
    if prefix.startswith("tab"):
        return f"table{num}"
    return f"image{num}"


def _extract_explicit_refs(text):
    refs = set()
    for m in REF_PATTERN.finditer(text):
        if m.group(1):
            refs.add(f"image{m.group(2)}")
        elif m.group(3):
            refs.add(f"figure{m.group(4)}")
        elif m.group(5):
            refs.add(f"table{m.group(6)}")
    return refs


def build_static_context_graph(context_id, store, knn_k=3):
 
    cinfo = store.get_context_tensors(context_id)
    dom = cinfo["domain"]
    dom_id = cinfo["domain_id"]
    cands = cinfo["candidates"]
    text_feats = cinfo["text_feats"] 
    vis_feats = cinfo["vis_feats"]   
    ocr_only = cinfo["ocr_only"]     

    n_t = text_feats.size(0)
    n_v = vis_feats.size(0)
    n_c = n_t + n_v

    text_cands = [c for c in cands if c["modality"] == "text"]
    vis_cands = [c for c in cands if c["modality"] == "visual"]

  
    node_type = torch.cat([
        torch.zeros(n_t, dtype=torch.long),
        torch.ones(n_v, dtype=torch.long),
    ], dim=0)

    max_bin = max([int(c.get("bin_idx", 0)) for c in cands] + [1])
    pos_list = []
    for i, c in enumerate(text_cands):
        seq_p = i / max(n_t - 1, 1)
        bin_p = int(c.get("bin_idx", 0)) / max_bin
        pos_list.append([seq_p, bin_p])
    for i, c in enumerate(vis_cands):
        seq_p = i / max(n_v - 1, 1)
        bin_p = int(c.get("bin_idx", 0)) / max_bin
        pos_list.append([seq_p, bin_p])
    node_pos = torch.tensor(pos_list, dtype=torch.float16) if pos_list else torch.zeros((0, 2), dtype=torch.float16)

    edge_set = set()

    def add_bidir(u, v, rel):
        if u != v:
            edge_set.add((u, v, rel))
            edge_set.add((v, u, rel))

  
    for i in range(n_t - 1):
        add_bidir(i, i + 1, REL_SEQUENTIAL)


    if n_v > 1:
        if dom == "video":
        
            for j in range(n_v - 1):
                add_bidir(n_t + j, n_t + j + 1, REL_SPATIAL)
        else:
        
            for j in range(n_v):
                bj = int(vis_cands[j].get("bin_idx", 0))
                for k in range(j + 1, n_v):
                    if int(vis_cands[k].get("bin_idx", 0)) == bj and abs(k - j) <= 2:
                        add_bidir(n_t + j, n_t + k, REL_SPATIAL)

         
            v_only = F.normalize(vis_feats[:, :768].float(), p=2, dim=-1)
            v_sim = torch.matmul(v_only, v_only.T)
            v_sim.fill_diagonal_(-1.0)
            top_vals, top_idxs = v_sim.max(dim=1)
            for j in range(n_v):
                if top_vals[j].item() > 0.35:
                    add_bidir(n_t + j, n_t + int(top_idxs[j].item()), REL_SPATIAL)

 
    vis_key_to_node = {}
    for j, vc in enumerate(vis_cands):
        vis_key_to_node[_norm_vis_key(vc["label"])] = n_t + j

    linked_vis_nodes = set()

   
    for i, tc in enumerate(text_cands):
        refs = _extract_explicit_refs(tc["text"])
        for r in refs:
            if r in vis_key_to_node:
                v_node = vis_key_to_node[r]
                add_bidir(i, v_node, REL_CROSS_EXPLICIT)
                linked_vis_nodes.add(v_node)

   
    if dom == "natural_image" and n_t > 0 and n_v > 0:
        for j, vc in enumerate(vis_cands):
            v_node = n_t + j
            v_bin = int(vc.get("bin_idx", 0))
            nearby = [i for i, tc in enumerate(text_cands) if abs(int(tc.get("bin_idx", 0)) - v_bin) <= 1]
       
            for i in nearby[:4]:
                add_bidir(i, v_node, REL_CROSS_EXPLICIT)

    elif dom == "video" and n_t > 0 and n_v > 0:
        for j, vc in enumerate(vis_cands):
            v_node = n_t + j
        
            center_t = int(round((j / max(n_v - 1, 1)) * max(n_t - 1, 0)))
            for offset in (-1, 0, 1):
                ti = center_t + offset
                if 0 <= ti < n_t:
                    add_bidir(ti, v_node, REL_CROSS_EXPLICIT)

 
    if dom == "scientific_paper" and n_t > 0 and n_v > 0:
        t_norm = F.normalize(text_feats.float(), p=2, dim=-1)  
        o_norm = F.normalize(ocr_only.float(), p=2, dim=-1)    
        o_valid = (ocr_only.float().norm(dim=-1) > 1e-4)      

        sim_mat = torch.matmul(o_norm, t_norm.T)             
        k_eff = min(knn_k, n_t)
        top_vals, top_idxs = torch.topk(sim_mat, k=k_eff, dim=1)

        for j in range(n_v):
            if not o_valid[j].item():
                continue
            v_node = n_t + j
            for r_idx in range(k_eff):
                if top_vals[j, r_idx].item() > 0.25:
                    t_node = int(top_idxs[j, r_idx].item())
                    add_bidir(t_node, v_node, REL_CROSS_KNN)

    if edge_set:
        edges_sorted = sorted(edge_set)
        edge_index = torch.tensor([[e[0] for e in edges_sorted], [e[1] for e in edges_sorted]], dtype=torch.long)
        edge_type = torch.tensor([e[2] for e in edges_sorted], dtype=torch.long)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_type = torch.zeros((0,), dtype=torch.long)

    return Data(
        x_text=text_feats,     
        x_vis=vis_feats,       
        node_type=node_type,     
        node_pos=node_pos,      
        edge_index=edge_index,  
        edge_type=edge_type,     
        domain_id=torch.tensor([dom_id], dtype=torch.long),
        num_nodes=n_c,
    )


class CRITStaticContextDataset(InMemoryDataset):
    def __init__(self, root=GRAPH_ROOT, knn_k=3):
        self.knn_k = knn_k
        super().__init__(root)
        self.load(self.processed_paths[0])
        with open(self.processed_paths[1], "r", encoding="utf-8") as f:
            self.ctx_id_to_idx = json.load(f)

    @property
    def raw_file_names(self):
        return []

    @property
    def processed_file_names(self):
        return ["crit_static_contexts.pt", "context_id_map.json"]

    def download(self):
        pass

    def process(self):
        print("Building deduplicated PyTorch Geometric InMemoryDataset for CRIT contexts")
        store = FeatureStore()
        data_list = []
        ctx_id_to_idx = {}

        for idx, cid in enumerate(tqdm(sorted(store.contexts.keys()), desc="Building static graphs")):
            g = build_static_context_graph(cid, store, knn_k=self.knn_k)
            data_list.append(g)
            ctx_id_to_idx[cid] = idx

        self.save(data_list, self.processed_paths[0])
        with open(self.processed_paths[1], "w", encoding="utf-8") as f:
            json.dump(ctx_id_to_idx, f)
        print(f"Serialized {len(data_list):,} unique context graphs -> {self.processed_paths[0]}")


class CRITQAGraphDataset(torch.utils.data.Dataset):

    def __init__(self, split_name, static_ds, qa_list, q_map, q_embs, ablation="none"):
        self.split_name = split_name
        self.static_ds = static_ds
        self.qa_list = qa_list
        self.q_map = q_map
        self.q_embs = q_embs
        self.ablation = ablation
        self._zero768 = torch.zeros(768, dtype=torch.float16)

    def __len__(self):
        return len(self.qa_list)

    def __getitem__(self, idx):
        qa = self.qa_list[idx]
        ctx_idx = self.static_ds.ctx_id_to_idx[qa["context_id"]]
        base = self.static_ds[ctx_idx]

        n_c = int(base.num_nodes)
        edge_index = base.edge_index
        edge_type = base.edge_type

        if self.ablation == "no_spatial" and edge_type.numel() > 0:
            keep = (edge_type != REL_SPATIAL)
            edge_index = edge_index[:, keep]
            edge_type = edge_type[keep]
        elif self.ablation == "no_knn" and edge_type.numel() > 0:
            keep = (edge_type != REL_CROSS_KNN)
            edge_index = edge_index[:, keep]
            edge_type = edge_type[keep]

        q_idx = self.q_map.get(qa["qa_id"])
        q_vec = self.q_embs[q_idx] if q_idx is not None else self._zero768

        q_src = torch.full((n_c,), n_c, dtype=torch.long)
        q_dst = torch.arange(n_c, dtype=torch.long)
        q_edge_index = torch.stack([q_src, q_dst], dim=0)
        q_edge_type = torch.full((n_c,), REL_QUERY_CONTEXT, dtype=torch.long)

        full_edge_index = torch.cat([edge_index, q_edge_index], dim=1)
        full_edge_type = torch.cat([edge_type, q_edge_type], dim=0)

        full_node_type = torch.cat([base.node_type, torch.tensor([2], dtype=torch.long)], dim=0)
        full_node_pos = torch.cat([base.node_pos, torch.zeros((1, 2), dtype=torch.float16)], dim=0)
        labels = torch.tensor(qa["labels"], dtype=torch.float32)

        return Data(
            x_text=base.x_text,
            x_vis=base.x_vis,
            x_query=q_vec.unsqueeze(0),
            node_type=full_node_type,
            node_pos=full_node_pos,
            edge_index=full_edge_index,
            edge_type=full_edge_type,
            domain_id=base.domain_id,
            y=labels,
            num_nodes=n_c + 1,
            qa_idx=torch.tensor([idx], dtype=torch.long),
        )


if __name__ == "__main__":
    ds = CRITStaticContextDataset()
    total_nodes = sum(int(g.num_nodes) for g in ds)
    rel_counts = torch.zeros(4, dtype=torch.long)
    for g in ds:
        if g.edge_type.numel() > 0:
            rel_counts += torch.bincount(g.edge_type, minlength=4)
    print(f"\nGraph Dataset Ready: {len(ds):,} unique contexts | Avg nodes/context: {total_nodes/len(ds):.1f}")
    print(f"  Sequential edges           : {rel_counts[0].item():,}")
    print(f"  Spatial/Temporal vis edges : {rel_counts[1].item():,}")
    print(f"  Cross-modal explicit edges : {rel_counts[2].item():,}")
    print(f"  Cross-modal k-NN edges     : {rel_counts[3].item():,}")