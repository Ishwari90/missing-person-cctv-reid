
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

## Tasks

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
