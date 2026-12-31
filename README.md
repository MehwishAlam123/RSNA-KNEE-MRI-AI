# RSNA Knee MRI Abnormality Detection

Multi-label classification of 12 knee abnormalities from MRI scans (DICOM), built for the RSNA Kaggle competition.

## Overview

This project is an end-to-end pipeline that reads raw knee MRI series and outputs a probability for each of these findings:

| Group | Labels |
|---|---|
| Ligaments | ACL, MCL |
| Menisci | Medial Meniscus, Lateral Meniscus |
| Osteoarthritis | Medial, Lateral, Patellofemoral |
| Other | Effusion, Synovitis, Baker’s cyst, Contusion, Fracture |

## Results

The metric is macro-averaged ROC-AUC across all 12 labels (0.5 is random, 1.0 is perfect).

| Version | Approach | Public score |
|---|---|---|
| Baseline | 1 slice per study, single train/validation split | 0.543 |
| **Final** | **3 slices, augmentation, 5-fold ensemble** | **0.603** |

The final model’s mean cross-validation score was **0.634 ± 0.032**. This is the best epoch of each fold, selected on that fold’s validation data, so it is an optimistic estimate.

## Pipeline

```mermaid
flowchart LR
    A[DICOM series] --> B[Select sagittal<br>fluid-sensitive series]
    B --> C[3 middle slices<br>normalized, 224×224]
    C --> D[ResNet18<br>5 folds]
    D --> E[Average probabilities]
    E --> F[submission.csv]
```

| Component | Details |
|---|---|
| Slice ordering | DICOM `InstanceNumber` |
| Model | ResNet18, trained from scratch, 12 outputs |
| Loss and optimizer | `BCEWithLogitsLoss`, Adam (lr 1e-4) |
| Training | 15 epochs per fold, batch size 8 |
| Augmentation | Horizontal flip, rotation (±15°), brightness and contrast |

## Challenges

- **Very few labels:** only 58 of 4,407 training studies (1.3%) have ground-truth labels. The model in this notebook trains on those 58.
- **Multilingual reports:** the remaining studies come with free-text radiology reports in several languages.
- **Offline scoring:** internet access is disabled, so the model uses no downloaded pretrained weights.

## Getting Started

The notebook is designed to run on Kaggle with a GPU.

1. Join the RSNA knee abnormality detection competition on Kaggle.
2. Upload `notebookc14a5a0928.ipynb` as a new Kaggle notebook.
3. Attach the competition dataset and enable a GPU accelerator.
4. Run all cells. The notebook writes `submission.csv` to `/kaggle/working/`.

## Tech Stack

Python, PyTorch, torchvision, pydicom, OpenCV, albumentations, scikit-learn, pandas, NumPy

## Future Work

- Use the radiology reports to create weak labels for the unlabeled studies.
- Load pretrained weights from an attached Kaggle dataset.
- Use more slices and combine sagittal, coronal and axial views.

## Disclaimer

This is a learning project and is not intended for clinical use.



**Mehwish**, B.Tech CSE (AI/ML), D.Y. Patil University  
GitHub: [@MehwishAlam123](https://github.com/MehwishAlam123)
