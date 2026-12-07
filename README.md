
# Facial Expression Recognition Using Deep Learning: Improving Robustness Under Real-World Conditions

**Course:** CSE 455 Computer Vision, Autumn 2026  
**Team:** Hsu Wai Hnin Kyaw, Larrianna Warner, Xuan Nhu Tran, Rina Yuan  
**Repository:** https://github.com/hsu01/emotion-detection

## Project Overview

Facial expressions are a key form of nonverbal communication, and automatic expression recognition has applications in human–computer interaction, education, and accessibility.

This project builds a deep-learning system that recognizes facial expressions from images and investigates how real-world conditions affect classification performance.

We compare convolutional neural networks trained from scratch with pretrained ResNet18 models, both with and without data augmentation.

**Input:** A cropped face image from FER2013 or a webcam frame.

**Output:** One of seven facial expression categories — angry, disgust, fear, happy, sad, surprise, or neutral — with per-class confidence scores.

### Research Questions

1. How much do changes in lighting, image rotation, and partial occlusion degrade facial expression recognition accuracy, and can targeted data augmentation improve robustness?

2. Are pretrained models more robust to these distortions than CNNs trained from scratch, and do they benefit equally from augmentation?

## Experiment Design (2×2)

We conduct four experiments to compare model architecture and data augmentation.

| Experiment | Model | Data Augmentation | Status |
|---|---|---|---|
| **A** | CNN trained from scratch | No | Training and validation completed |
| **B** | CNN trained from scratch | Yes | Training and validation completed (local run) |
| **C** | Pretrained ResNet18 | No | Training and validation completed |
| **D** | Pretrained ResNet18 | Yes | Training and validation completed |

All experiments use the same training, validation, and test splits to ensure fair comparisons.

Data augmentation is applied only to training images. Validation and test images remain unaugmented during standard accuracy evaluation.

### Experiment Notebooks

- **Experiment A:** `notebooks/01_baseline_cnn.ipynb`
- **Experiment B:** `notebooks/02_cnn_augmented.ipynb`
- **Experiment C:** `notebooks/03_resnet18_pretrained.ipynb`
- **Experiment D:** `notebooks/04_resnet18_augmented.ipynb`
- **Final evaluation:** `notebooks/05_final_evaluation.ipynb` — all four best checkpoints evaluated on the held-out test set (7,178 images) and distorted copies of it

Final evaluation completed December 6, 2026. Model checkpoints and the full results (comparison table, per-class metrics, confusion matrices, figures) live on Google Drive under `emotion-detection/checkpoints/` and `emotion-detection/results/final_evaluation/` — they are not committed to this repo (see `.gitignore`).

## Dataset — FER2013

We use the Facial Expression Recognition 2013 (FER2013) dataset, which contains 35,887 grayscale facial images across seven emotion categories.

**Dataset:** https://www.kaggle.com/datasets/msambare/fer2013

### Dataset Distribution

| Split | Images |
|---|---:|
| Training | 25,838 |
| Validation | 2,871 |
| Test (held out) | 7,178 |
| **Total** | **35,887** |

The official FER2013 training set contains 28,709 images.

We divide this set into training (90%) and validation (10%) using a stratified split with random seed 42.

The official test set remains untouched until final evaluation.

### Emotion Categories

The seven classes, in model index order, are:

1. Angry
2. Disgust
3. Fear
4. Happy
5. Neutral
6. Sad
7. Surprise

All images are resized to 48 × 48 pixels and converted to single-channel grayscale tensors.

Pixel values are normalized using mean 0.5 and standard deviation 0.5.

## Robustness Evaluation — Final Results

**Status: completed December 6, 2026** (`notebooks/05_final_evaluation.ipynb`). All four best checkpoints were evaluated on the held-out FER2013 test set (7,178 images) under nine conditions: original, dark (brightness ×0.5), bright (×1.5), rotation +15° / −15° / +30° / −30°, eye occlusion (rows 20–45% of image height), and mouth occlusion (rows 65–90%).

Test accuracy (%):

| Condition | A: CNN | B: CNN + aug | C: ResNet18 | D: ResNet18 + aug |
|---|---:|---:|---:|---:|
| Original | 55.93 | 54.76 | 62.73 | 67.25 |
| Dark | 49.76 | 51.84 | 59.74 | 66.70 |
| Bright | 51.76 | 52.58 | 56.94 | 63.40 |
| Rotation +15° | 40.92 | 51.02 | 47.56 | 57.90 |
| Rotation −15° | 42.94 | 50.67 | 47.80 | 58.04 |
| Rotation +30° | 33.78 | 36.85 | 42.55 | 52.41 |
| Rotation −30° | 34.23 | 37.11 | 42.76 | 53.66 |
| Eye occlusion | 40.50 | 43.33 | 53.34 | 53.65 |
| Mouth occlusion | 34.81 | 38.44 | 40.60 | 46.07 |
| **Average distorted** | **41.09** | **45.23** | **48.91** | **56.48** |

Experiment D achieved the highest average accuracy across the eight distorted conditions (56.48%), making it the strongest overall model in our evaluation. Augmentation improved average distorted accuracy for both architectures (CNN +4.14 points, ResNet18 +7.57 points). Mouth occlusion and ±30° rotation caused the largest drops.

These transformations simulate challenging conditions such as poor lighting, head rotation, and partially obscured facial features. Because FER2013 images are already cropped and aligned, these synthetic distortions do not fully represent live webcam conditions.

## Webcam Demo

`demo/webcam_demo.py` runs live facial expression recognition from a webcam using OpenCV Haar cascade face detection and any of the four trained checkpoints. See `demo/README.md` for usage.

---

## Experiment A — Baseline CNN (No Augmentation)

**Status: Training and validation evaluation completed — November 10, 2026.**

Experiment A establishes the baseline performance of a convolutional neural network trained from scratch without data augmentation.

This baseline is used to measure improvements from augmentation and pretrained models in Experiments B, C, and D.

### Model Configuration

| Parameter | Configuration |
|---|---|
| Architecture | Custom CNN |
| Training | From scratch |
| Trainable parameters | 1,274,823 |
| Input dimensions | 1 × 48 × 48 |
| Output classes | 7 |
| Data augmentation | None |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | CrossEntropyLoss |
| Batch size | 64 |
| Training epochs | 15 |
| Best checkpoint selection | Validation accuracy |
| Train/validation split | Stratified 90/10 |
| Random seed | 42 |

Both training and validation images use identical preprocessing transformations:

```python
transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((48, 48)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])
```

No random rotation, flipping, brightness adjustment, or other data augmentation is applied during Experiment A training.

### Training Results

The baseline CNN was trained for 15 epochs using the FER2013 training split.

| Metric | Result |
|---|---:|
| Best validation accuracy | **56.29%** |
| Macro F1-score | **46.45%** |
| Best epoch | **14** |
| Final training accuracy | 57.88% |
| Final validation accuracy | 55.97% |
| Training epochs | 15 |

The best model checkpoint was saved at epoch 14 based on validation accuracy.

Training accuracy increased throughout the training process, while validation accuracy began to plateau toward the later epochs.

Validation loss also increased after reaching its minimum, suggesting some overfitting.

### Per-Class Validation Performance

| Emotion | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Angry | 0.5294 | 0.4060 | 0.4596 |
| Disgust | 0.0000 | 0.0000 | 0.0000 |
| Fear | 0.4071 | 0.2512 | 0.3107 |
| Happy | 0.7593 | 0.8213 | 0.7891 |
| Neutral | 0.5323 | 0.5806 | 0.5554 |
| Sad | 0.3733 | 0.5797 | 0.4542 |
| Surprise | 0.7917 | 0.5994 | 0.6822 |

**Overall validation accuracy:** 56.29%

**Macro F1-score:** 46.45%

### Key Observations

**1. Happy expressions are recognized most successfully.**

The model achieves 82.13% recall and an F1-score of 0.7891 for happy expressions.

**2. Disgust is particularly difficult to classify.**

The model achieves 0% recall for disgust. This category is underrepresented in FER2013, which may contribute to poor performance.

**3. Fear is frequently confused with sadness.**

The confusion matrix shows that the CNN struggles to distinguish fear from visually similar expressions.

**4. Some overfitting is observed.**

Training accuracy continues to improve while validation accuracy plateaus around 55–56%.

**5. The baseline provides a reference for future experiments.**

Experiment B will investigate whether data augmentation improves generalization.

Experiments C and D will examine the effect of transfer learning using ResNet18.

### Saved Experiment A Artifacts

The following files have been generated and verified:

| File | Description |
|---|---|
| `best_baseline_cnn.pth` | Best model checkpoint |
| `history_baseline.json` | Training and validation metrics across 15 epochs |
| `classification_report.json` | Per-class precision, recall, F1-score, and accuracy |
| `confusion_matrix.png` | Normalized validation confusion matrix |
| `training_curves.png` | Training and validation loss/accuracy graphs |

These artifacts are stored in Google Drive:

```text
MyDrive/
└── emotion-detection/
    └── checkpoints/
        └── A_baseline/
            ├── best_baseline_cnn.pth
            ├── history_baseline.json
            ├── classification_report.json
            ├── confusion_matrix.png
            └── training_curves.png
```

Model checkpoints and generated results are not committed to GitHub.

### Experiment A Notebook

The completed notebook is available at:

[Experiment A — Baseline CNN](notebooks/01_baseline_cnn.ipynb)

The notebook includes:

- Dataset download and exploration
- Data preprocessing
- Stratified training/validation split
- CNN architecture
- Model training
- Checkpoint saving
- Validation classification report
- Confusion matrix
- Training loss and accuracy visualization

**Important:** All reported Experiment A performance metrics are from the validation set, not the official held-out test set.

---

## Experiment B: CNN with Data Augmentation

**Status: Training and validation evaluation completed, November 20, 2026.**

Experiment B uses the exact same CNN as Experiment A, but this time the training pictures get randomly changed a little every time the model sees them. We flip them, tilt them, make them brighter or darker, and sometimes cover a small part of the face.

Everything else is the same as Experiment A (model, split, seed, learning rate, epochs), so any difference in the results comes from the augmentation.

### Model Configuration

| Parameter | Configuration |
|---|---|
| Architecture | Custom CNN (same as Experiment A) |
| Training | From scratch |
| Trainable parameters | 1,274,823 |
| Input dimensions | 1 × 48 × 48 |
| Output classes | 7 |
| Data augmentation | **Yes (training images only)** |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | CrossEntropyLoss |
| Batch size | 64 |
| Training epochs | 15 |
| Best checkpoint selection | Validation accuracy |
| Train/validation split | Stratified 90/10 |
| Random seed | 42 |
| Hardware | Apple Silicon GPU (MPS), run locally |

### Augmentations

Each augmentation goes with one of the real-world problems from our research question:

| Augmentation | What it does | Real-world problem it copies |
|---|---|---|
| `RandomHorizontalFlip()` | flips the face left/right half the time | faces can point either way |
| `RandomRotation(15)` | tilts the face up to 15° either way | people tilt their heads |
| `ColorJitter(brightness=0.4)` | makes it anywhere from 60% to 140% as bright | bad lighting |
| `RandomErasing(p=0.25, scale=(0.02, 0.15))` | 1 in 4 pictures gets a small gray box over part of the face | something covering the face |

We kept these a little weaker than the robustness tests (30° tilts, 50% / 150% brightness), so the robustness tests still check whether the model can handle situations it didn't train on.

Training transform:

```python
transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((48, 48)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.4),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
    transforms.RandomErasing(p=0.25, scale=(0.02, 0.15)),
])
```

Validation images use the same transform as Experiment A, with no augmentation.

### Training Results

The augmented CNN was trained for 15 epochs using the FER2013 training split.

| Metric | Result |
|---|---:|
| Best validation accuracy | **55.17%** |
| Macro F1-score | **44.42%** |
| Best epoch | **15** |
| Final training accuracy | 47.35% |
| Final validation accuracy | 55.17% |
| Training epochs | 15 |

The best checkpoint was the last epoch, and validation loss was still going down, so the model was still improving when training stopped.

### Per-Class Validation Performance

| Emotion | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Angry | 0.5045 | 0.4211 | 0.4590 |
| Disgust | 0.0000 | 0.0000 | 0.0000 |
| Fear | 0.3540 | 0.1390 | 0.1996 |
| Happy | 0.7434 | 0.8546 | 0.7951 |
| Neutral | 0.5513 | 0.4980 | 0.5233 |
| Sad | 0.3544 | 0.6046 | 0.4468 |
| Surprise | 0.7382 | 0.6404 | 0.6858 |

**Overall validation accuracy:** 55.17%

**Macro F1-score:** 44.42%

### Key Observations

**1. About 1 point lower than Experiment A (55.17% vs 56.29%).**

Augmentation didn't help accuracy on normal validation pictures, at least not in 15 epochs.

**2. No more overfitting.**

Validation loss keeps going down the whole time, and training accuracy stays below validation accuracy because the training pictures are harder.

**3. The model hadn't finished learning.**

The best epoch was the last one. Augmented models usually need more epochs, but we kept 15 to compare fairly with A.

**4. Weak emotions didn't improve.**

Disgust is still 0, and fear got worse (F1 0.31 to 0.20).

**5. The model guesses "sad" too often.**

Many fear, disgust, angry, and neutral faces get predicted as sad, so sad has high recall (0.60) but low precision (0.35).

### Saved Experiment B Artifacts

| File | Description |
|---|---|
| `best_cnn_augmented.pth` | Best model checkpoint |
| `history_cnn_augmented.json` | Training and validation metrics across 15 epochs |
| `classification_report.json` | Per-class precision, recall, F1-score, and accuracy |
| `confusion_matrix.png` | Normalized validation confusion matrix |
| `training_curves.png` | Training and validation loss/accuracy graphs |
| `comparison_vs_A.csv` | Side-by-side comparison with Experiment A |

These are saved locally in `results/B_augmented/` and will be uploaded to the team Drive:

```text
MyDrive/
└── emotion-detection/
    └── checkpoints/
        └── B_augmented/
```

Model checkpoints and generated results are not committed to GitHub.

### Experiment B Notebook

The completed notebook is available at:

[Experiment B: CNN with Data Augmentation](notebooks/02_cnn_augmented.ipynb)

The notebook includes:

- Dataset download and exploration
- Data preprocessing and augmentation
- Stratified training/validation split
- Augmented sample visualization
- CNN architecture
- Model training
- Checkpoint saving
- Validation classification report
- Confusion matrix
- Training loss and accuracy visualization
- Comparison with Experiment A

**Important:** All reported Experiment B performance metrics are from the validation set, not the official held-out test set.

---
## Experiment C - Pretrained ResNet18 (No Augmentation)

**Status: Training and validation evaluation completed - November 23, 2026.**

Experiment C uses ResNet18 pretrained on ImageNet and fine-tunes it on FER2013 without data augmentation.

Instead of training a CNN from scratch, we use pretrained weights as the starting point and replace the original classification layer with a new layer that predicts the seven FER2013 emotion categories.

### Model Configuration

| Parameter | Configuration |
|---|---|
| Architecture | ResNet18 |
| Pretrained weights | ImageNet IMAGENET1K_V1 |
| Training | Fine-tuning pretrained model |
| Input dimensions | 3 × 224 × 224 |
| Output classes | 7 |
| Data augmentation | None |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | CrossEntropyLoss |
| Batch size | 64 |
| Training epochs | 15 |
| Best checkpoint selection | Validation accuracy |
| Train/validation split | Stratified 90/10 |
| Random seed | 42 |

### Preprocessing

FER2013 images are originally 48 × 48 grayscale images. For ResNet18, they are resized to 224 × 224 and converted to three channels.

Training and validation images use the same transformations:

```python
transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels = 3),
    transforms.ToTensor(),
    transforms.Normalize(mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225]
    )
])
```

ImageNet mean and standard deviation values are used to match the preprocessing expected by the pretrained model.

### Model Architecture

- Base model: ResNet18 with pretrained ImageNet weights.
- Final layer: The original 1000-class fully connected layer is replaced with a new fully connected layer with seven outputs.
- Training: All model parameters are fine-tuned using the FER2013 training split.

### Training Results

| Metric | Result |
|---|---:|
| Best validation accuracy | **63.15%** |
| Macro F1-score | **58.43%** |
| Best epoch | **4** |
| Final training accuracy | 97.28% |
| Final validation accuracy | 61.65% |
| Training epochs | 15 |

The best checkpoint was saved at epoch 4 based on validation accuracy.

### Per-Class Validation Performance

| Emotion | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Angry | 0.5037 | 0.6792 | 0.5784 |
| Disgust | 0.7368 | 0.3182 | 0.4444 |
| Fear | 0.5256 | 0.2756 | 0.3616 |
| Happy | 0.8708 | 0.8213 | 0.8453 |
| Neutral | 0.5542 | 0.6593 | 0.6022 |
| Sad | 0.5087 | 0.4824 | 0.4952 |
| Surprise | 0.7081 | 0.8265 | 0.7627 |

**Overall validation accuracy:** 63.15%

**Macro F1-score:** 58.43%

**Weighted F1-score:** 62.30%

### Key Observations

1. ResNet18 outperforms the baseline CNN on validation accuracy. Experiment C achieves 63.15%, compared with 56.29% for Experiment A.
2. Happy and surprise are recognized most successfully. Happy achieves an F1-score of 84.53%, followed by surprise at 76.27%.
3. Fear remains difficult to classify. It has the lowest F1-score at 36.16%. It is frequently confused with sad, angry, and surprise.
4. Disgust has relatively high precision but low recall. Its precision is 73.68%, while recall is 31.82%, meaning the model misses many disgust examples.
5. **Overfitting is observed.** Training accuracy increases to approximately 97%, while validation accuracy peaks at 63.15% at epoch 4 and then plateaus. Validation loss increases as training continues.
6. Transfer learning improves standard validation performance. The results suggest that pretrained ResNet18 provides a stronger starting point than the custom CNN trained from scratch.

### Saved Experiment C Artifacts

| File | Description |
|---|---|
| `best_resnet18_pretrained.pth` | Best model checkpoint |
| `history_resnet18_pretrained.json` | Training and validation metrics across 15 epochs |
| `confusion_matrix.png` | Normalized validation confusion matrix |
| `training_curves.png` | Training and validation loss/accuracy graphs |

These artifacts are stored in Google Drive:

```text
MyDrive/
└── emotion-detection/
    └── checkpoints/
        └── experiment_C/
            ├── best_resnet18_pretrained.pth
            └── history_resnet18_pretrained.json
```

The confusion matrix and training curves should also be saved for the final report.

Model checkpoints and generated results are not committed to GitHub.

### Experiment C Notebook

The completed notebook is available at:

[Experiment C — Pretrained ResNet18](notebooks/03_resnet18_pretrained.ipynb)

The notebook includes:

- Dataset download and exploration
- Data preprocessing and ImageNet normalization
- Stratified training/validation split
- ResNet18 architecture with pretrained ImageNet weights
- Model training and fine-tuning
- Checkpoint saving
- Validation classification report
- Confusion matrix
- Training loss and accuracy visualization

Important: All reported Experiment C performance metrics are from the validation set, not the official held-out test set.

---
## Experiment D - Pretrained ResNet18 (With Augmentation)

**Status: Training and validation evaluation completed - December 5, 2026.**

Experiment D fine-tunes the same ImageNet-pretrained ResNet18 as Experiment C, but applies the same data augmentation used in Experiment B to the training images.

Everything except the training transform is identical to Experiment C (model, split, seed, optimizer, learning rate, epochs), so any difference in results comes from augmentation.

### Model Configuration

| Parameter | Configuration |
|---|---|
| Architecture | ResNet18 |
| Pretrained weights | ImageNet IMAGENET1K_V1 |
| Training | Fine-tuning pretrained model |
| Input dimensions | 3 x 224 x 224 |
| Output classes | 7 |
| Data augmentation | **Yes (training images only)** |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | CrossEntropyLoss |
| Batch size | 64 |
| Training epochs | 15 |
| Best checkpoint selection | Validation accuracy |
| Train/validation split | Stratified 90/10 |
| Random seed | 42 |
| Hardware | Colab T4 GPU (about 115-125 s per epoch) |

### Preprocessing and Augmentation

Training transform (same augmentations as Experiment B):

```python
transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.4),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    transforms.RandomErasing(p=0.25, scale=(0.02, 0.15)),
])
```

Validation images use the same transform as Experiment C, with no augmentation.

### Training Results

| Metric | Result |
|---|---:|
| Best validation accuracy | **68.03%** |
| Macro F1-score | **65.33%** |
| Weighted F1-score | **67.51%** |
| Best epoch | **14** |
| Final training accuracy | 76.72% |
| Final validation accuracy | 65.87% |
| Training epochs | 15 |

The best checkpoint was saved at epoch 14 based on validation accuracy.

### Per-Class Validation Performance

| Emotion | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Angry | 0.5851 | 0.6892 | 0.6329 |
| Disgust | 0.9091 | 0.4545 | 0.6061 |
| Fear | 0.5926 | 0.4293 | 0.4979 |
| Happy | 0.8470 | 0.8740 | 0.8603 |
| Neutral | 0.5945 | 0.6976 | 0.6419 |
| Sad | 0.6005 | 0.5197 | 0.5572 |
| Surprise | 0.7537 | 0.8013 | 0.7768 |

**Overall validation accuracy:** 68.03%

**Macro F1-score:** 65.33%

**Weighted F1-score:** 67.51%

### Key Observations

1. **Best validation accuracy of the four experiments.** Experiment D reaches 68.03%, compared with 63.15% for Experiment C (+4.9 points) and 56.29% for Experiment A.
2. **Much less overfitting than C.** Training accuracy ends at 76.72% versus 97.28% in C, and validation loss stays around 0.93-1.03 instead of rising to about 2.0.
3. **Every class improved over C.** Happy (F1 0.8603) and surprise (0.7768) are recognized best.
4. **Weak classes improved the most.** Disgust F1 rose from 0.4444 to 0.6061 and fear from 0.3616 to 0.4979. Disgust has only 44 validation images, so its 45% recall (about 20 images) is noisy.
5. **Fear and sad are still the hardest.** Fear (43% recall) is spread across sad (16%), angry (14%), neutral (13%) and surprise (11%). Disgust is still misread as angry 27% of the time. Sad is confused with neutral (18%) and angry (14%).
6. **Validation accuracy is noisy.** It varies between about 63.6% and 68.0% over epochs 9-15, so the best-epoch figure is slightly optimistic. Training accuracy was still rising at epoch 15, so more epochs might help.

### Saved Experiment D Artifacts

| File | Description |
|---|---|
| `best_resnet18_augmented.pth` | Best model checkpoint |
| `history_resnet18_augmented.json` | Training and validation metrics across 15 epochs |
| `classification_report.json` | Per-class precision, recall, F1-score, and accuracy |
| `confusion_matrix.png` | Normalized validation confusion matrix |
| `training_curves.png` | Training and validation loss/accuracy graphs |

These artifacts are stored in Google Drive:

```text
MyDrive/
└── emotion-detection/
    └── checkpoints/
        └── D_resnet18_augmented/
            ├── best_resnet18_augmented.pth
            ├── history_resnet18_augmented.json
            ├── classification_report.json
            ├── confusion_matrix.png
            └── training_curves.png
```

Model checkpoints and generated results are not committed to GitHub.

### Experiment D Notebook

The completed notebook is available at:

[Experiment D - Pretrained ResNet18 with Augmentation](notebooks/04_resnet18_augmented.ipynb)

The notebook includes:

- Dataset download and exploration
- Data preprocessing and augmentation
- Stratified training/validation split
- ResNet18 architecture with pretrained ImageNet weights
- Model training and fine-tuning
- Checkpoint saving
- Validation classification report
- Confusion matrix
- Training loss and accuracy visualization

Important: All reported Experiment D performance metrics are from the validation set, not the official held-out test set.

---

## Comparison of Experiments A-D (Validation Set)

| Exp | Model | Augmentation | Best val acc | Macro F1 | Disgust F1 | Fear F1 |
|---|---|---|---:|---:|---:|---:|
| A | CNN from scratch | No | 56.29% (epoch 14) | 0.4645 | 0.0000 | 0.3107 |
| B | CNN from scratch | Yes | 55.17% (epoch 15) | 0.4442 | 0.0000 | 0.1996 |
| C | Pretrained ResNet18 | No | 63.15% (epoch 4) | 0.5843 | 0.4444 | 0.3616 |
| D | Pretrained ResNet18 | Yes | 68.03% (epoch 14) | 0.6533 | 0.6061 | 0.4979 |

- **Pretraining helps:** +6.9 points without augmentation (A to C) and +12.9 points with it (B to D).
- **Augmentation helps the pretrained model but not the small CNN:** +4.9 points for ResNet18 (C to D) versus -1.1 points for the CNN (A to B). The augmented CNN was still improving when training stopped, so it may be undertrained.
- **Caveat:** these are single runs with one seed on the validation set, so differences of about one point are within noise. Final test-set and robustness results are still to come.

---

## Repository Structure

```text
emotion-detection/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── # FER2013 dataset (not committed)
├── notebooks/
│   ├── 01_baseline_cnn.ipynb
│   ├── 02_cnn_augmented.ipynb
│   └── 03_resnet18_pretrained.ipynb
│   └── 04_resnet18_augmented.ipynb
├── src/
│   └── # Shared model, dataset, and evaluation modules
├── results/
│   └── # Generated figures and tables (not committed)
└── demo/
    └── # Webcam demonstration (planned)
```

## Setup — Google Colab

Google Colab is the recommended environment for running the experiments.

A local Python installation is not required.

### 1. Prepare Kaggle Credentials

1. Sign in to https://www.kaggle.com/settings/api.
2. Under Legacy API Credentials, create a legacy API key and download `kaggle.json`.
3. Keep the credentials private.
4. Open the FER2013 dataset page and complete any required access prompts.

Never upload `kaggle.json` to GitHub or share your Kaggle API key.

### 2. Open the Notebook

1. Visit https://colab.research.google.com/.
2. Select **Open notebook → GitHub**.
3. Enter the repository URL:

   https://github.com/hsu01/emotion-detection

4. Open `notebooks/01_baseline_cnn.ipynb`.
5. Create a working copy in Google Drive.
6. Select **Runtime → Change runtime type → T4 GPU**.
7. Connect to the runtime.

### 3. Configure Kaggle Access

In the Colab Secrets panel, add:

- `KAGGLE_USERNAME`
- `KAGGLE_KEY`

Use the corresponding values from your Kaggle API credentials.

Enable notebook access for both secrets.

Install Kaggle if necessary:

```python
!pip install -q kaggle
```

### 4. Download and Verify the Dataset

Run the notebook's dataset setup cells.

Expected dataset counts:

```text
Official training images: 28709
Official test images: 7178
Total images: 35887
```

After the stratified split:

```text
Train: 25838
Val: 2871
Test (held out): 7178
```

Expected batch shape:

```text
torch.Size([64, 1, 48, 48])
```

The baseline CNN should produce seven output scores per image.

### 5. Run Experiment A

Run the notebook sections in order:

1. Imports and GPU setup
2. Dataset download and exploration
3. Preprocessing and data loaders
4. CNN model initialization
5. Training
6. Validation evaluation and visualization

For the completed baseline configuration:

```python
NUM_EPOCHS = 15

CHECKPOINT_DIR = (
    "/content/drive/MyDrive/emotion-detection/"
    "checkpoints/A_baseline"
)
```

Mount Google Drive before saving checkpoints.

The best checkpoint is selected based on validation accuracy.

### Optional — Two-Epoch Smoke Test

Before a fresh full training run, a two-epoch smoke test can verify that the pipeline works.

Use a separate checkpoint directory:

```python
CHECKPOINT_DIR = (
    "/content/drive/MyDrive/emotion-detection/"
    "checkpoints/A_smoke"
)
```

Set:

```python
NUM_EPOCHS = 2
```

After the smoke test, recreate the model and optimizer before starting a fresh 15-epoch baseline run.

Do not continue training the smoke-test model as if it were a new baseline.

### Reproducing Evaluation

Load the best checkpoint:

```python
checkpoint = torch.load(
    checkpoint_path,
    map_location=device,
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
```

Evaluate using the validation loader and generate:

- Classification report
- Confusion matrix
- Training curves

Save the generated artifacts to the `A_baseline` Google Drive directory.

Do not evaluate on the official test set until the team's final evaluation protocol is ready.

## Optional Local Setup

Clone the repository:

```bash
git clone https://github.com/hsu01/emotion-detection.git
cd emotion-detection
```

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

The current notebook uses Google Colab-specific paths and authentication. Local execution requires adapting those cells.

## Collaboration Guidelines

- Keep experiment notebooks inside `notebooks/`.
- Use separate Git branches and pull requests for collaborative changes.
- Maintain consistent dataset splits across Experiments A–D.
- Preserve the stratified 90/10 training/validation split with seed 42.
- Apply data augmentation only to training images.
- Keep validation preprocessing consistent across experiments.
- Reserve the official test set for final evaluation.
- Record model configurations, hyperparameters, and results.
- Do not commit datasets, checkpoints, or private credentials.
- Share generated artifacts separately through Google Drive.

## Project Milestones

| Date | Milestone |
|---|---|
| Nov 10–12 | Dataset setup, preprocessing, and baseline CNN (Experiment A) |
| Nov 16 | Pretrained model comparison and data augmentation (Experiments B–D) |
| Nov 23 | Robustness evaluation: lighting, rotation, and occlusion |
| Nov 30 | Webcam demonstration and error analysis |
| Dec 10 | **Final presentation** |
| Dec 14 | **Final report due** |

## Current Progress

### Completed

- [x] Repository structure created
- [x] FER2013 dataset downloaded
- [x] Data preprocessing implemented
- [x] Stratified train/validation split created
- [x] Baseline CNN implemented
- [x] Two-epoch smoke test completed
- [x] Full 15-epoch baseline training completed
- [x] Best model checkpoint saved
- [x] Validation classification report generated
- [x] Confusion matrix generated
- [x] Training curves generated
- [x] Experiment A artifacts saved to Google Drive
- [x] Completed Experiment A notebook committed to GitHub
- [x] Experiment B: CNN with augmentation (training and validation)
- [x] Experiment C — ResNet18 without augmentation
- [x] Experiment D — ResNet18 with augmentation

### Remaining

- [ ] Final test-set evaluation
- [ ] Robustness evaluation under lighting changes
- [ ] Robustness evaluation under rotations
- [ ] Robustness evaluation under occlusions
- [ ] Webcam demonstration
- [ ] Final model comparison
- [ ] Presentation and final report

## Notes

FER2013 is class-imbalanced, with relatively few disgust images and many happy images.

For this reason, evaluation includes per-class precision, recall, F1-score, and confusion matrices in addition to overall accuracy.

Experiment A serves as the baseline for investigating whether augmentation and transfer learning improve classification accuracy and robustness under challenging conditions.

The official FER2013 test set remains held out for final evaluation.
