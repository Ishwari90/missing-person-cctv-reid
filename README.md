
# Missing-Person CCTV Search

An end-to-end data and machine-learning benchmarking project for a missing-person CCTV search pipeline.

## Objective

The project evaluates text, image, face, camera, occlusion, and video-tracklet retrieval methods that could support a CCTV-based missing-person search system.

## Workflow

1. Literature review and requirement analysis
2. Dataset ingestion and metadata indexing
3. Data cleaning and validation
4. Feature engineering
5. Model definition and training
6. Retrieval evaluation
7. Model comparison and visualization
8. Reproducible deliverable packaging

## Tasks Implemented

### Task 1 — Text-based Person Search

Searches a gallery of people using a natural-language description.

Approach:

- CLIP image-text embeddings
- Fine-grained visual-text alignment
- Rank-1, Rank-5, Rank-10, and mAP evaluation
- Ranked retrieval examples and comparison plots

Best observed strategy:

- CLIP baseline

### Task 2 — Multimodal Body, Text, and Face Retrieval

Combines body appearance, language features, and face evidence for clothing-change person retrieval.

Approach:

- Body identity embeddings
- Metadata-derived text features
- InsightFace facial embeddings
- Face-quality filtering
- Candidate-set recall
- Body/text/face score fusion
- Degraded-face ablation

Main observation:

- Body Re-ID was the strongest primary retrieval signal.
- Face evidence required quality filtering and graceful fallback.
- This notebook is a paper-inspired prototype rather than an exact reproduction of MT-FQENet.

### Task 3 — Occlusion-robust Person Re-ID

Evaluates person retrieval when the body is partially hidden.

Approach:

- ResNet-50 baseline
- Synthetic rectangular occlusion augmentation
- CENet-style attention and feature erasure
- Market-1501 and Occluded-ReID evaluation
- Training curves, attention maps, and success/failure examples

Best observed strategy:

- ResNet-50 with synthetic occlusion augmentation

### Task 4 — Unsupervised New-camera Adaptation

Studies adaptation to an unlabeled target camera or dataset.

Approach:

- Market-1501 source training
- MSMT17 target adaptation
- Pseudo-label generation using clustering
- Camera-aware pseudo-label refinement
- Ordinary clustering versus CCIOL-style adaptation
- Cross-camera evaluation and clustering-purity analysis

Main observation:

- The no-adaptation source model performed better than the tested adaptation variants, showing the importance of validating pseudo-label quality before deployment.

### Task 5 — Video Tracklet Person Re-ID

Uses multiple CCTV frames from the same person tracklet instead of relying on a single image.

Approach:

- MARS tracklet indexing
- Frame sampling and short-tracklet filtering
- ResNet-50 frame encoder
- Temporal average aggregation
- Adaptive spatio-temporal aggregation
- Temporal attention visualization
- Tracklet retrieval examples

Best observed strategy:

- Adaptive spatio-temporal aggregation for Rank-1 retrieval
- Temporal averaging for slightly better mAP

## Key Outcomes

- Processed more than **230,000 images** and **20,000 video tracklets**.
- Improved MARS Rank-1 retrieval from **10.69% to 28.07%** using temporal aggregation.
- Improved Market-1501 Rank-1 from **75.62% to 76.48%** using synthetic occlusion training.
- Compared models using Rank-1, Rank-5, Rank-10, mAP, accuracy, candidate recall, clustering purity, and inference time.
- Created training curves, model-comparison graphs, retrieval visualizations, attention maps, and failure-case analyses.
- Saved checkpoints, result tables, plots, and final deliverable archives for reproducibility.

## Project Relevance

The project supports the following components of a CCTV search system:

- Text-based witness search
- Body-based person Re-ID
- Face-guided evidence fusion
- Occlusion-robust retrieval
- Camera-domain adaptation
- Video-tracklet aggregation
- Ranked candidate generation for human verification
  

- [Task 1 — Text-based Person Search](./notebooks/task-1-text-based-person-search-final.ipynb)
- [Task 2 — Multimodal Retrieval](./notebooks/task-2-face-body-text-multimodal-fusion%20(1).ipynb)
- [Task 3 — Occlusion-robust Person Re-ID](./notebooks/task-3-occlusion-robust-person-reid-final.ipynb)
- [Task 4 — Unsupervised New-camera Adaptation](./notebooks/task-4-unsupervised-new-camera-adaptation.ipynb)
- [Task 5 — Video Tracklet Re-ID](./notebooks/task-5-video-tracklet-reid%20(1).ipynb)

## Kaggle Notebooks' links:
1. Text_Based_Person_Search : https://www.kaggle.com/code/ishwarideore/task-1-text-based-person-search-final
2. Face_Body_Text_Multimodal_Fusion : https://www.kaggle.com/code/ishwarideore/task2-face-body-text-multimodal-fusion
3. Occlusion-Robust Person ReID : https://www.kaggle.com/code/ishwarideore/task-3-occlusion-robust-person-reid-final
4. Unsupervised New-Camera Adaptation : https://www.kaggle.com/code/ishwarideore/task-4-unsupervised-new-camera-adaptation
5. Video/Tracklet ReID : https://www.kaggle.com/code/ishwarideore/task-5-video-tracklet-reid

## Key results

- MARS Rank-1 improved from 10.69% to 28.07% using temporal tracklet aggregation.
- Market-1501 Rank-1 improved from 75.62% to 76.48% using synthetic occlusion training.
- Processed 230,000+ images and 20,000+ video tracklets.
- Compared models using Rank-1, mAP, accuracy, candidate recall, clustering purity, and inference time.

## Tools

Python, Pandas, NumPy, PyTorch, Torchvision, ResNet-50, CLIP, InsightFace, Matplotlib, Kaggle.

## Notes

This repository contains the notebooks, results, visualizations, and documentation. Dataset files and large model checkpoints are not stored in GitHub.
