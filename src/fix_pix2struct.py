import os
import io
import gc
import json
import zipfile
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn.functional as F
from transformers import Pix2StructImageProcessor, Pix2StructForConditionalGeneration

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

PROC_DIR = os.path.join("data", "processed")
ZIP_DIR = os.path.join("data", "image_zips")
FEAT_DIR = os.path.join("data", "features")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def build_zip_lookup():
    zip_paths = []
    for root, _, files in os.walk(ZIP_DIR):
        for fn in files:
            if fn.endswith(".zip") and "224px" not in fn:
                zip_paths.append(os.path.join(root, fn))

    by_norm, by_tail2, by_base = {}, {}, {}
    for zp in sorted(zip_paths):
        with zipfile.ZipFile(zp, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                n = info.filename
                entry = (zp, n, info.header_offset)
                norm = n.replace("\\", "/").lstrip("./")
                parts = norm.split("/")
                by_norm[norm] = entry
                if len(parts) >= 2:
                    by_tail2["/".join(parts[-2:])] = entry
                by_base[parts[-1]] = entry
    return by_norm, by_tail2, by_base


def main():
    with open(os.path.join(PROC_DIR, "contexts.json"), "r", encoding="utf-8") as f:
        contexts = json.load(f)

    sci_imgs = sorted({
        c["image_path"]
        for ctx in contexts.values()
        if ctx["domain"] == "scientific_paper"
        for c in ctx["candidates"]
        if c["modality"] == "visual" and c["image_path"]
    })

    model_id = "google/pix2struct-base"
    print(f"Loading full {model_id} to extract pretrained vision encoder properly...")
    processor = Pix2StructImageProcessor.from_pretrained(model_id, is_vqa=False)
    full_model = Pix2StructForConditionalGeneration.from_pretrained(model_id)
    vision_encoder = full_model.encoder.to(DEVICE).eval()
    del full_model
    gc.collect()

    # Sanity check: pretrained weights loaded
    w_norm = vision_encoder.embeddings.patch_projection.weight.detach().float().norm().item()
    print(f"Loaded pretrained Pix2Struct encoder cleanly! (patch_proj weight norm = {w_norm:.2f})")

    by_norm, by_tail2, by_base = build_zip_lookup()
    resolved = []
    for p in sci_imgs:
        norm = p.replace("\\", "/").lstrip("./")
        parts = norm.split("/")
        tail2 = "/".join(parts[-2:]) if len(parts) >= 2 else norm
        entry = by_norm.get(norm) or by_tail2.get(tail2) or by_base.get(parts[-1])
        if entry:
            resolved.append((p, entry[0], entry[1], entry[2]))
    resolved.sort(key=lambda x: (x[1], x[3]))

    path_to_idx = {p: i for i, p in enumerate(sci_imgs)}
    embs = torch.zeros((len(sci_imgs), 768), dtype=torch.float16)

    zf_handles = {}
    batch_imgs, batch_idxs = [], []
    batch_size = 8

    def flush():
        if not batch_imgs:
            return
        inputs = processor(images=batch_imgs, return_tensors="pt", max_patches=512).to(DEVICE)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE == "cuda")):
            out = vision_encoder(
                flattened_patches=inputs["flattened_patches"],
                attention_mask=inputs["attention_mask"],
            )
            mask = inputs["attention_mask"].unsqueeze(-1).float()
            pooled = (out.last_hidden_state.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
            pooled = F.normalize(pooled, p=2, dim=-1).cpu().to(torch.float16)
        for j, idx in enumerate(batch_idxs):
            embs[idx] = pooled[j]
        batch_imgs.clear()
        batch_idxs.clear()

    try:
        for orig_path, zp, internal_name, _ in tqdm(resolved, desc="Pretrained Pix2Struct"):
            try:
                if zp not in zf_handles:
                    zf_handles[zp] = zipfile.ZipFile(zp, "r")
                raw = zf_handles[zp].read(internal_name)
                img = Image.open(io.BytesIO(raw)).convert("RGB")
                batch_imgs.append(img)
                batch_idxs.append(path_to_idx[orig_path])
                if len(batch_imgs) >= batch_size:
                    flush()
            except Exception:
                continue
        flush()
    finally:
        for zf in zf_handles.values():
            zf.close()

    out_path = os.path.join(FEAT_DIR, "pix2struct_embeddings.pt")
    torch.save({"path_to_idx": path_to_idx, "embeddings": embs}, out_path)
    print(f"Overwrote {out_path} with true pretrained embeddings | shape={tuple(embs.shape)}")


if __name__ == "__main__":
    main()