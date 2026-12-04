import os
import sys
import time
import argparse
import requests
from tqdm import tqdm
from huggingface_hub import HfApi, hf_hub_download

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

RAW_DIR = os.path.join("data", "raw")
IMG_ZIP_DIR = os.path.join("data", "image_zips")
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(IMG_ZIP_DIR, exist_ok=True)

CRIT_REPO = "KU-MIIL/CRIT"
SPIQA_REPO = "google/spiqa"
GQA_IMG_URL = "https://downloads.cs.stanford.edu/nlp/data/gqa/images.zip"

TRAIN_JSONS = [
    "video_train_final_data_cot.json",         
    "gqa_train_final_data_cot.json",              
    "scientific_paper_train_final_data_cot.json", 
]


def with_retry(fn, max_retries=10, base_delay=3):
    for attempt in range(1, max_retries + 1):
        try:
            return fn()
        except Exception as e:
            if attempt == max_retries:
                raise
            wait = min(base_delay * attempt, 20)
            print(f"  [Attempt {attempt}/{max_retries} failed: {type(e).__name__}: {e}] Retrying in {wait}s")
            time.sleep(wait)


def download_url_resumable(url, dest_path):
    for attempt in range(1, 15):
        existing = os.path.getsize(dest_path) if os.path.exists(dest_path) else 0
        headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=60) as r:
                if r.status_code == 416:
                    print(f"  Already complete: {dest_path}")
                    return dest_path
                r.raise_for_status()

                is_resumed = r.status_code == 206
                mode = "ab" if is_resumed else "wb"
                if not is_resumed:
                    existing = 0

                content_len = int(r.headers.get("content-length", 0))
                total = existing + content_len if content_len else None

                with open(dest_path, mode) as f, tqdm(
                    total=total,
                    initial=existing,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                    desc=os.path.basename(dest_path),
                ) as pbar:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))
            return dest_path
        except Exception as e:
            print(f"Download interrupted (attempt {attempt}/14): {e}] Resuming in 5s")
            time.sleep(5)
    raise RuntimeError(f"Failed to download {url} after retries.")


def download_jsons():
    print(" Downloading CRIT Training CoT JSONs (~1.44 GB total) ")
    for fname in TRAIN_JSONS:
        print(f"\n-> {fname}")
        with_retry(lambda f=fname: hf_hub_download(
            repo_id=CRIT_REPO,
            filename=f,
            repo_type="dataset",
            local_dir=RAW_DIR,
        ))
    print("\nAll training JSONs downloaded to data\\raw\\")


def download_images():
    api = HfApi()

    print("\nVideo Frames (activitynet.zip 7.4 GB from KU-MIIL/CRIT)")
    with_retry(lambda: hf_hub_download(
        repo_id=CRIT_REPO,
        filename="activitynet.zip",
        repo_type="dataset",
        local_dir=IMG_ZIP_DIR,
    ))

    print("\nScientific Paper Figures (google/spiqa)")
    spiqa_files = with_retry(lambda: api.list_repo_files(repo_id=SPIQA_REPO, repo_type="dataset"))
    target_zips = [
        f for f in spiqa_files
        if f.endswith(".zip") and ("train_val_Images" in f or "testA_Images" in f)
    ]
    print("  Found SPIQA image archives:", target_zips)
    for zf in target_zips:
        print(f"  -> Downloading {zf}...")
        with_retry(lambda f=zf: hf_hub_download(
            repo_id=SPIQA_REPO,
            filename=f,
            repo_type="dataset",
            local_dir=IMG_ZIP_DIR,
        ))

    print("\nNatural Images (GQA images.zip 20.3 GB from stanford)")
    gqa_zip = os.path.join(IMG_ZIP_DIR, "gqa_images.zip")
    download_url_resumable(GQA_IMG_URL, gqa_zip)

    print("\nAll image archives ready in data\\image_zips\\")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["jsons", "images", "all"], default="jsons")
    args = parser.parse_args()

    if args.only in ("jsons", "all"):
        download_jsons()
    if args.only in ("images", "all"):
        download_images()