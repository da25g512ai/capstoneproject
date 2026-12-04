# Per-Domain Error Analysis — Query-Guided R-GAT (Full)

## 1. Failure Mode Breakdown by Domain

| Outcome / Failure Mode | Natural Images | Video Frames | Scientific Papers | Overall |
| :--- | :---: | :---: | :---: | :---: |
| Full Success (All Evidence in Top-5) | 343 (40.0%) | 89 (24.3%) | 36 (9.4%) | 468 (29.1%) |
| Downstream Text Hop Missed (Multi-Hop Chain Break) | 278 (32.4%) | 103 (28.1%) | 111 (29.0%) | 492 (30.6%) |
| Visual Hop Missed (Text Found, Image > Rank 5) | 158 (18.4%) | 95 (26.0%) | 76 (19.8%) | 329 (20.5%) |
| Partial Mixed-Modality Recall (Both Modalities Incomplete) | 62 (7.2%) | 68 (18.6%) | 8 (2.1%) | 138 (8.6%) |
| Complete Miss (0 Evidence in Top-5) | 17 (2.0%) | 11 (3.0%) | 152 (39.7%) | 180 (11.2%) |

## 2. Impact of Candidate Pool Size (Distractor Overload)

| Pool Size Bucket | Samples | Recall@5 | MRR | nDCG@5 |
| :--- | :---: | :---: | :---: | :---: |
| Small (<=20) | 435 | 0.7053 | 0.8003 | 0.6632 |
| Medium (21-50) | 650 | 0.6703 | 0.7852 | 0.6374 |
| Large (>50) | 522 | 0.4053 | 0.5297 | 0.3748 |

## 3. Scientific Paper Visual Retrieval vs. OCR Density

| Paper OCR Density | Samples | Visual R@1 | Visual nDCG@5 |
| :--- | :---: | :---: | :---: |
| rich_ocr (>=20 chars) | 383 | 0.2272 | 0.4475 |

## 4. Representative Failure Case Studies

### Natural Images

1. **`natural-image-01577`** (Pool=42, Rel=3, nDCG@5=0.000, Rel Ranks=[7, 25, 32], Rel Mods=['visual', 'text', 'text'])
   * **Question:** What white object in image 1 is to the left of the object that was installed in the year 2003?
   * **Top-5 Predicted Modalities / Hits:** [('text', 0), ('visual', 0), ('visual', 0), ('text', 0), ('visual', 0)]

2. **`natural-image-03319`** (Pool=50, Rel=2, nDCG@5=0.000, Rel Ranks=[8, 11], Rel Mods=['visual', 'text'])
   * **Question:** What is the color of the object in image 2 that is owned by the archive which stores the Historic Procession event?
   * **Top-5 Predicted Modalities / Hits:** [('visual', 0), ('text', 0), ('visual', 0), ('text', 0), ('text', 0)]

3. **`natural-image-03721`** (Pool=48, Rel=2, nDCG@5=0.000, Rel Ranks=[6, 14], Rel Mods=['visual', 'text'])
   * **Question:** What is the color of the object in image 2 that was originally standardized by the regulatory committee established in 1927?
   * **Top-5 Predicted Modalities / Hits:** [('visual', 0), ('visual', 0), ('text', 0), ('visual', 0), ('text', 0)]

### Video Frames

1. **`video-05589`** (Pool=40, Rel=3, nDCG@5=0.000, Rel Ranks=[7, 9, 11], Rel Mods=['visual', 'visual', 'text'])
   * **Question:** What in the image is displays the achievement that symbolizes the concept of human potential?
   * **Top-5 Predicted Modalities / Hits:** [('visual', 0), ('visual', 0), ('text', 0), ('visual', 0), ('text', 0)]

2. **`video-04496`** (Pool=20, Rel=3, nDCG@5=0.000, Rel Ranks=[7, 11, 17], Rel Mods=['visual', 'visual', 'text'])
   * **Question:** What food in the image appears before the item  symbolizing homemade care is used?
   * **Top-5 Predicted Modalities / Hits:** [('text', 0), ('visual', 0), ('visual', 0), ('visual', 0), ('text', 0)]

3. **`video-04366`** (Pool=13, Rel=4, nDCG@5=0.000, Rel Ranks=[6, 7, 8, 12], Rel Mods=['visual', 'text', 'visual', 'visual'])
   * **Question:** What object does the person in the image point to after working on the structure used during a renovation event?
   * **Top-5 Predicted Modalities / Hits:** [('text', 0), ('visual', 0), ('text', 0), ('visual', 0), ('text', 0)]

### Scientific Papers

1. **`scientific-paper-09292`** (Pool=13, Rel=1, nDCG@5=0.000, Rel Ranks=[10], Rel Mods=['visual'])
   * **Question:** Which model is trained for 390k iterations using the hyperparameter setting that was first tested on the dataset where LMD outputs the highest abnormality score on original images?
   * **Top-5 Predicted Modalities / Hits:** [('visual', 0), ('visual', 0), ('visual', 0), ('visual', 0), ('visual', 0)]

2. **`scientific-paper-09288`** (Pool=112, Rel=3, nDCG@5=0.000, Rel Ranks=[10, 12, 15], Rel Mods=['visual', 'text', 'text'])
   * **Question:** Which task uses the metric that adjusts algorithm ratings based on performance over time and is also used to evaluate agents?
   * **Top-5 Predicted Modalities / Hits:** [('text', 0), ('text', 0), ('visual', 0), ('visual', 0), ('visual', 0)]

3. **`scientific-paper-09183`** (Pool=97, Rel=3, nDCG@5=0.000, Rel Ranks=[10, 14, 58], Rel Mods=['visual', 'visual', 'text'])
   * **Question:** How many epochs is used to train the model whose focus shifts after being affected by a perturbation in the last layer's activation?
   * **Top-5 Predicted Modalities / Hits:** [('visual', 0), ('visual', 0), ('text', 0), ('text', 0), ('visual', 0)]
