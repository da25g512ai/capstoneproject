# Query Guided R-GAT for Multimodal Multi-Hop Evidence Retrieval (CRIT)

**Author:** Faizal Ahamed I M (DA25G512)  
**Dataset:** [KU-MIIL/CRIT](https://huggingface.co/datasets/KU-MIIL/CRIT) (CVPR 2026)

## Pipeline Overview
1. Deduplicated Index (src/build_dataset_index.py): 4446 unique contexts (7242 Train / 866 Val / 1607 Test QA pairs zero context overlap)
2. Phase 1 Offline Feature Extraction (src/extract_features.py, src/fix_pix2struct.py): Domain-routed float16 features using all-mpnet-base-v2, SciBERT, SigLIP, Pix2Struct and RapidOCR
3. Baselines (src/run_bm25_baseline.py, src/run_baselines.py): Sparse BM25 (+/- Scientific OCR) and Dense Dual Encoder (ListNet loss)
4. Phase 2 4 Query Guided R-GAT (src/graph_dataset.py, src/rgat_model.py, src/train_rgat.py): PyTorch Geometric InMemoryDataset with 5 discrete edge types (sequential, spatial/temporal, cross modal explicit, scientific semantic k-NN, and unidirectional query-context), 2 layer GatedResidual R-GAT and Cross Attention Relevance Scorer trained with ListNet loss (Adamw, lr=1e-4)
5. Analysis & Inference (src/analyze_and_plot.py, src/inference_demo.py): Automated LaTeX/CSV tables, 4 matplotlib figures, per domain error analysis and single query ranking demo

## Reproduction Order
```cmd
python src/download_data.py --only all
python src/build_dataset_index.py
python src/extract_features.py --stage all
python src/fix_pix2struct.py
python src/run_bm25_baseline.py
python src/run_baselines.py
python src/graph_dataset.py
python src/train_rgat.py --ablation all --epochs 15
python src/analyze_and_plot.py
python src/inference_demo.py --domain video --idx 0