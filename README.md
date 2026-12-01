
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

- Task 1: Text-based person search
- Task 2: Body, text, and face-guided retrieval
- Task 3: Occlusion-robust person Re-ID
- Task 4: Unsupervised camera adaptation
- Task 5: Video-tracklet Re-ID

## Key results

- MARS Rank-1 improved from 10.69% to 28.07% using temporal tracklet aggregation.
- Market-1501 Rank-1 improved from 75.62% to 76.48% using synthetic occlusion training.
- Processed 230,000+ images and 20,000+ video tracklets.
- Compared models using Rank-1, mAP, accuracy, candidate recall, clustering purity, and inference time.

## Tools

Python, Pandas, NumPy, PyTorch, Torchvision, ResNet-50, CLIP, InsightFace, Matplotlib, Kaggle.

## Evidence

[Kaggle notebook collection](PASTE_YOUR_KAGGLE_COLLECTION_LINK_HERE)

## Notes

This repository contains the notebooks, results, visualizations, and documentation. Dataset files and large model checkpoints are not stored in GitHub.
