import os
import io
import gc
import json
import time
import zipfile
import argparse
import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn.functional as F
from transformers import (
    AutoTokenizer,
    AutoModel,
    AutoImageProcessor,
    SiglipVisionModel,
    Pix2StructImageProcessor,
    Pix2StructVisionModel,
)
from sentence_transformers import SentenceTransformer
from rapidocr_onnxruntime import RapidOCR

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

PROC_DIR = os.path.join("data", "processed")
ZIP_DIR = os.path.join("data", "image_zips")
FEAT_DIR = os.path.join("data", "features")
os.makedirs(FEAT_DIR, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_index():
    with open(os.path.join(PROC_DIR, "contexts.json"), "r", encoding="utf-8") as f:
        contexts = json.load(f)
    with open(os.path.join(PROC_DIR, "qa_index.json"), "r", encoding="utf-8") as f:
        qa_splits = json.load(f)
    return contexts, qa_splits


def encode_scibert(texts, batch_size=64, max_len=256):
    model_id = "allenai/scibert_scivocab_uncased"
    print(f"Loading {model_id} on {DEVICE}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).to(DEVICE).eval()

    embs = []
    with torch.no_grad():
        for i in tqdm(range(0, len(texts), batch_size), desc="SciBERT encoding"):
            batch = texts[i : i + batch_size]
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            ).to(DEVICE)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE == "cuda")):
                out = model(**enc)
                mask = enc["attention_mask"].unsqueeze(-1).float()
                pooled = (out.last_hidden_state.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
                pooled = F.normalize(pooled, p=2, dim=-1)

            embs.append(pooled.cpu().to(torch.float16))

    del model, tokenizer
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    return torch.cat(embs, dim=0) if embs else torch.zeros((0, 768), dtype=torch.float16)


def encode_mpnet(texts, batch_size=64):
    model_id = "sentence-transformers/all-mpnet-base-v2"
    print(f"Loading {model_id} on {DEVICE}...")
    model = SentenceTransformer(model_id, device=DEVICE)
    arr = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    del model
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    return torch.from_numpy(arr).to(torch.float16)


def run_text_stage(contexts, qa_splits):
    text_out = os.path.join(FEAT_DIR, "text_embeddings.pt")
    query_out = os.path.join(FEAT_DIR, "query_embeddings.pt")

    if os.path.exists(text_out) and os.path.exists(query_out):
        print("[Stage 1: Text] Already exists — skipping.")
        return

    print("\n Extracting Domain-Routed Text & Query Embeddings (float16) ")

    gen_texts_set = set()
    sci_texts_set = set()

    for ctx in contexts.values():
        is_sci = ctx["domain"] == "scientific_paper"
        target_set = sci_texts_set if is_sci else gen_texts_set
        for c in ctx["candidates"]:
            if c["modality"] == "text":
                target_set.add(c["text"])

    gen_q_list, sci_q_list = [], []
    for split_name, items in qa_splits.items():
        for qa in items:
            if qa["domain"] == "scientific_paper":
                sci_q_list.append((qa["qa_id"], qa["question"]))
            else:
                gen_q_list.append((qa["qa_id"], qa["question"]))

    gen_texts = sorted(gen_texts_set)
    sci_texts = sorted(sci_texts_set)
    print(f"  Unique general text segments : {len(gen_texts):,}")
    print(f"  Unique scientific segments   : {len(sci_texts):,}")
    print(f"  General queries              : {len(gen_q_list):,}")
    print(f"  Scientific queries           : {len(sci_q_list):,}")

    gen_all = gen_texts + [q for _, q in gen_q_list]
    gen_embs = encode_mpnet(gen_all, batch_size=64)
    gen_txt_embs = gen_embs[: len(gen_texts)]
    gen_q_embs = gen_embs[len(gen_texts) :]

    sci_all = sci_texts + [q for _, q in sci_q_list]
    sci_embs = encode_scibert(sci_all, batch_size=64)
    sci_txt_embs = sci_embs[: len(sci_texts)]
    sci_q_embs = sci_embs[len(sci_texts) :]

    text_to_idx = {}
    for i, t in enumerate(gen_texts):
        text_to_idx[f"gen::{t}"] = i
    offset = len(gen_texts)
    for i, t in enumerate(sci_texts):
        text_to_idx[f"sci::{t}"] = offset + i
    all_txt_embs = torch.cat([gen_txt_embs, sci_txt_embs], dim=0)

    torch.save({"key_to_idx": text_to_idx, "embeddings": all_txt_embs}, text_out)
    print(f"  Saved {text_out} | shape={tuple(all_txt_embs.shape)} dtype={all_txt_embs.dtype}")

    qa_to_idx = {}
    for i, (qid, _) in enumerate(gen_q_list):
        qa_to_idx[qid] = i
    q_offset = len(gen_q_list)
    for i, (qid, _) in enumerate(sci_q_list):
        qa_to_idx[qid] = q_offset + i
    all_q_embs = torch.cat([gen_q_embs, sci_q_embs], dim=0)

    torch.save({"qa_to_idx": qa_to_idx, "embeddings": all_q_embs}, query_out)
    print(f"  Saved {query_out} | shape={tuple(all_q_embs.shape)} dtype={all_q_embs.dtype}")

def build_zip_lookup():
    """Indexes all zip archives and stores (zip_path, internal_name, header_offset)."""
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


def resolve_image_paths(img_paths, lookup):
    by_norm, by_tail2, by_base = lookup
    resolved = []
    missing = []
    for p in img_paths:
        norm = p.replace("\\", "/").lstrip("./")
        parts = norm.split("/")
        tail2 = "/".join(parts[-2:]) if len(parts) >= 2 else norm
        base = parts[-1]
        entry = by_norm.get(norm) or by_tail2.get(tail2) or by_base.get(base)
        if entry:
            resolved.append((p, entry[0], entry[1], entry[2]))
        else:
            missing.append(p)
    resolved.sort(key=lambda x: (x[1], x[3]))
    return resolved, missing


def open_image_from_zip(zf_handles, zp, internal_name):
    if zp not in zf_handles:
        zf_handles[zp] = zipfile.ZipFile(zp, "r")
    raw = zf_handles[zp].read(internal_name)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    return img


def run_ocr_stage(contexts, zip_lookup):
    ocr_json_path = os.path.join(FEAT_DIR, "sci_ocr_texts.json")
    ocr_emb_path = os.path.join(FEAT_DIR, "sci_ocr_embeddings.pt")

    sci_imgs = sorted({
        c["image_path"]
        for ctx in contexts.values()
        if ctx["domain"] == "scientific_paper"
        for c in ctx["candidates"]
        if c["modality"] == "visual" and c["image_path"]
    })

    ocr_map = {}
    if os.path.exists(ocr_json_path):
        with open(ocr_json_path, "r", encoding="utf-8") as f:
            ocr_map = json.load(f)

    remaining = [p for p in sci_imgs if p not in ocr_map]
    print(f"\n Scientific Paper OCR ({len(ocr_map):,}/{len(sci_imgs):,} already done) ")

    if remaining:
        resolved, missing = resolve_image_paths(remaining, zip_lookup)
        for mp in missing:
            ocr_map[mp] = ""

        ocr_engine = RapidOCR()
        zf_handles = {}
        processed_since_save = 0

        try:
            for orig_path, zp, internal_name, _ in tqdm(resolved, desc="RapidOCR (Sci Figures)"):
                try:
                    img = open_image_from_zip(zf_handles, zp, internal_name)
                    w, h = img.size
                    max_side = max(w, h)
                    if max_side > 1024:
                        scale = 1024.0 / max_side
                        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BILINEAR)
                    arr = np.array(img)
                    result, _ = ocr_engine(arr)
                    if result:
                        txt = " ".join(item[1].strip() for item in result if item[1].strip())
                    else:
                        txt = ""
                except Exception:
                    txt = ""

                ocr_map[orig_path] = txt
                processed_since_save += 1

                if processed_since_save >= 500:
                    with open(ocr_json_path, "w", encoding="utf-8") as f:
                        json.dump(ocr_map, f)
                    processed_since_save = 0
        finally:
            for zf in zf_handles.values():
                zf.close()
            with open(ocr_json_path, "w", encoding="utf-8") as f:
                json.dump(ocr_map, f)

        print(f"  Saved OCR texts for {len(ocr_map):,} scientific figures -> {ocr_json_path}")

    if not os.path.exists(ocr_emb_path):
        print("  Encoding scientific OCR texts with frozen SciBERT...")
        ocr_texts = [ocr_map.get(p, "") or "figure" for p in sci_imgs]
        ocr_embs = encode_scibert(ocr_texts, batch_size=64, max_len=256)
        # Zero out embeddings for images where OCR found nothing
        for i, p in enumerate(sci_imgs):
            if not ocr_map.get(p, "").strip():
                ocr_embs[i].zero_()
        path_to_idx = {p: i for i, p in enumerate(sci_imgs)}
        torch.save({"path_to_idx": path_to_idx, "embeddings": ocr_embs}, ocr_emb_path)
        print(f"  Saved {ocr_emb_path} | shape={tuple(ocr_embs.shape)} dtype={ocr_embs.dtype}")
    else:
        print("  [SciBERT OCR Embeddings] Already exists — skipping.")

def extract_siglip(img_paths, zip_lookup, batch_size=32):
    out_path = os.path.join(FEAT_DIR, "siglip_embeddings.pt")
    if os.path.exists(out_path):
        print("  [SigLIP Embeddings] Already exists — skipping.")
        return

    model_id = "google/siglip-base-patch16-224"
    print(f"\n  Loading {model_id} on {DEVICE} for {len(img_paths):,} NI + Video images...")
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = SiglipVisionModel.from_pretrained(model_id).to(DEVICE).eval()

    resolved, missing = resolve_image_paths(img_paths, zip_lookup)
    print(f"  Resolved: {len(resolved):,} | Missing: {len(missing):,}")

    path_to_idx = {p: i for i, p in enumerate(img_paths)}
    embs = torch.zeros((len(img_paths), 768), dtype=torch.float16)

    zf_handles = {}
    batch_imgs, batch_idxs = [], []

    def flush():
        if not batch_imgs:
            return
        inputs = processor(images=batch_imgs, return_tensors="pt").to(DEVICE)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE == "cuda")):
            out = model(**inputs)
            vec = out.pooler_output if getattr(out, "pooler_output", None) is not None else out.last_hidden_state.mean(dim=1)
            vec = F.normalize(vec.float(), p=2, dim=-1).cpu().to(torch.float16)
        for j, idx in enumerate(batch_idxs):
            embs[idx] = vec[j]
        batch_imgs.clear()
        batch_idxs.clear()

    try:
        for orig_path, zp, internal_name, _ in tqdm(resolved, desc="SigLIP Vision"):
            try:
                img = open_image_from_zip(zf_handles, zp, internal_name)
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

    torch.save({"path_to_idx": path_to_idx, "embeddings": embs}, out_path)
    print(f"  Saved {out_path} | shape={tuple(embs.shape)} dtype={embs.dtype}")

    del model, processor
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()


def extract_pix2struct(img_paths, zip_lookup, batch_size=8):
    out_path = os.path.join(FEAT_DIR, "pix2struct_embeddings.pt")
    if os.path.exists(out_path):
        print("  [Pix2Struct Embeddings] Already exists — skipping.")
        return

    model_id = "google/pix2struct-base"
    print(f"\n  Loading {model_id} on {DEVICE} for {len(img_paths):,} Scientific Paper images")
    processor = Pix2StructImageProcessor.from_pretrained(model_id, is_vqa=False)
    model = Pix2StructVisionModel.from_pretrained(model_id).to(DEVICE).eval()

    resolved, missing = resolve_image_paths(img_paths, zip_lookup)
    print(f"  Resolved: {len(resolved):,} | Missing: {len(missing):,}")

    path_to_idx = {p: i for i, p in enumerate(img_paths)}
    embs = torch.zeros((len(img_paths), 768), dtype=torch.float16)

    zf_handles = {}
    batch_imgs, batch_idxs = [], []

    def flush():
        if not batch_imgs:
            return
        inputs = processor(
            images=batch_imgs,
            return_tensors="pt",
            max_patches=512,
        ).to(DEVICE)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE == "cuda")):
            out = model(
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
        for orig_path, zp, internal_name, _ in tqdm(resolved, desc="Pix2Struct Vision"):
            try:
                img = open_image_from_zip(zf_handles, zp, internal_name)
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

    torch.save({"path_to_idx": path_to_idx, "embeddings": embs}, out_path)
    print(f"  Saved {out_path} | shape={tuple(embs.shape)} dtype={embs.dtype}")

    del model, processor
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()


def run_vision_stage(contexts, zip_lookup):
    print("\nExtracting Domain-Routed Vision Embeddings (float16)")
    siglip_imgs = sorted({
        c["image_path"]
        for ctx in contexts.values()
        if ctx["domain"] in ("natural_image", "video")
        for c in ctx["candidates"]
        if c["modality"] == "visual" and c["image_path"]
    })
    sci_imgs = sorted({
        c["image_path"]
        for ctx in contexts.values()
        if ctx["domain"] == "scientific_paper"
        for c in ctx["candidates"]
        if c["modality"] == "visual" and c["image_path"]
    })

    extract_siglip(siglip_imgs, zip_lookup, batch_size=32)
    extract_pix2struct(sci_imgs, zip_lookup, batch_size=8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=["text", "ocr", "vision", "all"],
        default="all",
    )
    args = parser.parse_args()

    t0 = time.time()
    contexts, qa_splits = load_index()

    if args.stage in ("text", "all"):
        run_text_stage(contexts, qa_splits)

    if args.stage in ("ocr", "vision", "all"):
        print("\nIndexing image zip byte offsets for sequential HDD reads...")
        zip_lookup = build_zip_lookup()
        if args.stage in ("ocr", "all"):
            run_ocr_stage(contexts, zip_lookup)
        if args.stage in ("vision", "all"):
            run_vision_stage(contexts, zip_lookup)

    elapsed = (time.time() - t0) / 60.0
    print(f"\nPhase 1 Feature Extraction complete in {elapsed:.1f} minutes!")


if __name__ == "__main__":
    main()