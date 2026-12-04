import os
import time
import json
from huggingface_hub import HfApi, hf_hub_download

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

DATASET_ID = "KU-MIIL/CRIT"
RAW_DIR = os.path.join("data", "raw")
os.makedirs(RAW_DIR, exist_ok=True)

BENCHMARK_FILES = [
    "natural_image_benchmark_total_for_eval_refined.json",
    "video_benchmark_total_for_eval_refined.json",
    "scientific_paper_benchmark_total_for_eval_refined.json",
]

def with_retry(fn, max_retries=8, base_delay=2):
    for attempt in range(1, max_retries + 1):
        try:
            return fn()
        except Exception as e:
            if attempt == max_retries:
                raise
            wait = min(base_delay * attempt, 15)
            print(f"  [Attempt {attempt}/{max_retries} failed: {type(e).__name__}] Retrying in {wait}s...")
            time.sleep(wait)

def main():
    api = HfApi()

    print(" Exact File Sizes in KU-MIIL/CRIT")
    info = with_retry(lambda: api.repo_info(repo_id=DATASET_ID, repo_type="dataset", files_metadata=True))
    for sibling in info.siblings:
        size_mb = (sibling.size or 0) / (1024 * 1024)
        print(f"  {sibling.rfilename:<55} {size_mb:>8.2f} MB")

    print("\nREADME.md")
    readme_path = with_retry(lambda: hf_hub_download(
        repo_id=DATASET_ID, filename="README.md", repo_type="dataset", local_dir=RAW_DIR
    ))
    with open(readme_path, "r", encoding="utf-8") as f:
        print(f.read())

    print("\n Downloading & Inspecting the 3 Benchmark Files")
    for fname in BENCHMARK_FILES:
        print(f"\nDownloading {fname}...")
        local_path = with_retry(lambda f=fname: hf_hub_download(
            repo_id=DATASET_ID, filename=f, repo_type="dataset", local_dir=RAW_DIR
        ))
        with open(local_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        print(f"--- {fname} ---")
        print(f"  Type: {type(data).__name__} | Total samples: {len(data)}")
        sample = data[0] if isinstance(data, list) else next(iter(data.values()))
        print(f"  Keys: {list(sample.keys())}")
        for k, v in sample.items():
            preview = str(v)[:250].replace("\n", " ")
            print(f"    {k} ({type(v).__name__}): {preview}")

if __name__ == "__main__":
    main()