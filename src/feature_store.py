import os
import json
import torch
import torch.nn.functional as F

PROC_DIR = os.path.join("data", "processed")
FEAT_DIR = os.path.join("data", "features")

DOMAIN_TO_ID = {
    "natural_image": 0,
    "video": 1,
    "scientific_paper": 2,
}


def listnet_loss(scores, labels):
    labels = labels.float()
    pos_sum = labels.sum()
    if pos_sum <= 0:
        return scores.sum() * 0.0
    target_dist = labels / pos_sum
    log_probs = F.log_softmax(scores, dim=0)
    return -(target_dist * log_probs).sum()


class FeatureStore:
    def __init__(self):
        with open(os.path.join(PROC_DIR, "contexts.json"), "r", encoding="utf-8") as f:
            self.contexts = json.load(f)
        with open(os.path.join(PROC_DIR, "qa_index.json"), "r", encoding="utf-8") as f:
            self.qa_splits = json.load(f)

        ocr_json = os.path.join(FEAT_DIR, "sci_ocr_texts.json")
        if os.path.exists(ocr_json):
            with open(ocr_json, "r", encoding="utf-8") as f:
                self.ocr_texts = json.load(f)
        else:
            self.ocr_texts = {}

        txt_blob = torch.load(os.path.join(FEAT_DIR, "text_embeddings.pt"), map_location="cpu", weights_only=False)
        self.txt_map = txt_blob["key_to_idx"]
        self.txt_embs = txt_blob["embeddings"] 

        q_blob = torch.load(os.path.join(FEAT_DIR, "query_embeddings.pt"), map_location="cpu", weights_only=False)
        self.q_map = q_blob["qa_to_idx"]
        self.q_embs = q_blob["embeddings"] 

        sig_blob = torch.load(os.path.join(FEAT_DIR, "siglip_embeddings.pt"), map_location="cpu", weights_only=False)
        self.sig_map = sig_blob["path_to_idx"]
        self.sig_embs = sig_blob["embeddings"] 

        pix_blob = torch.load(os.path.join(FEAT_DIR, "pix2struct_embeddings.pt"), map_location="cpu", weights_only=False)
        self.pix_map = pix_blob["path_to_idx"]
        self.pix_embs = pix_blob["embeddings"] 

        ocr_blob = torch.load(os.path.join(FEAT_DIR, "sci_ocr_embeddings.pt"), map_location="cpu", weights_only=False)
        self.ocr_map = ocr_blob["path_to_idx"]
        self.ocr_embs = ocr_blob["embeddings"] 
        self._zero768 = torch.zeros(768, dtype=torch.float16)

    def get_query_vec(self, qa_id):
        idx = self.q_map.get(qa_id)
        return self.q_embs[idx] if idx is not None else self._zero768

    def get_context_tensors(self, context_id):

        ctx = self.contexts[context_id]
        dom = ctx["domain"]
        dom_id = DOMAIN_TO_ID[dom]
        is_sci = (dom == "scientific_paper")
        prefix = "sci::" if is_sci else "gen::"

        txt_vecs = []
        vis_vecs = []
        ocr_vecs = []
        modalities = []

        for c in ctx["candidates"]:
            modalities.append(c["modality"])
            if c["modality"] == "text":
                idx = self.txt_map.get(prefix + c["text"])
                v = self.txt_embs[idx] if idx is not None else self._zero768
                txt_vecs.append(v)
            else:
                p = c["image_path"]
                if is_sci:
                    p_idx = self.pix_map.get(p)
                    v_raw = self.pix_embs[p_idx] if p_idx is not None else self._zero768
                    o_idx = self.ocr_map.get(p)
                    o_raw = self.ocr_embs[o_idx] if o_idx is not None else self._zero768
                else:
                    s_idx = self.sig_map.get(p)
                    v_raw = self.sig_embs[s_idx] if s_idx is not None else self._zero768
                    o_raw = self._zero768
                vis_vecs.append(torch.cat([v_raw, o_raw], dim=0)) 
                ocr_vecs.append(o_raw)

        text_feats = torch.stack(txt_vecs, dim=0) if txt_vecs else torch.zeros((0, 768), dtype=torch.float16)
        vis_feats = torch.stack(vis_vecs, dim=0) if vis_vecs else torch.zeros((0, 1536), dtype=torch.float16)
        ocr_only = torch.stack(ocr_vecs, dim=0) if ocr_vecs else torch.zeros((0, 768), dtype=torch.float16)

        return {
            "text_feats": text_feats,
            "vis_feats": vis_feats,
            "ocr_only": ocr_only,
            "modalities": modalities,
            "domain_id": dom_id,
            "domain": dom,
            "candidates": ctx["candidates"],
        }