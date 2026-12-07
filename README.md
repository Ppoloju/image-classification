# Image Classification on Fashion-MNIST

CodeNova AI/ML Internship, Batch 02 | Task 4

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ppoloju/image-classification/blob/main/Task4_Image_Classification.ipynb)

## Overview
An image classification pipeline on Fashion-MNIST (70,000 grayscale 28 x 28 images in 10 clothing classes). A lightweight convolutional neural network is trained and evaluated on every class, with a confusion matrix and an inference demonstration that shows the predicted class, the actual class and the confidence. Every code cell in the notebook is followed by a short "Learnings" section that explains what the code does and what was understood from the output.

## Dataset
| Source | Link |
|---|---|
| Fashion-MNIST (official, MIT licence) | https://github.com/zalandoresearch/fashion-mnist |
| Reference paper (Xiao, Rasul and Vollgraf, 2017) | https://arxiv.org/abs/1708.07747 |
| Kaggle CSV version | https://www.kaggle.com/datasets/zalando-research/fashionmnist |
| MNIST (optional alternative) | http://yann.lecun.com/exdb/mnist/ |

The data is downloaded automatically through Keras, with an OpenML fallback. To use MNIST, set `CONFIG["dataset"]` to `"mnist"` in the notebook.

## What the notebook covers
- Dataset loading, class balance check and sample images
- Pixel normalisation to the range 0 to 1, with checks that confirm the range
- Stratified train, validation and test split
- CNN with batch normalisation and dropout, trained with early stopping and learning-rate reduction
- Training curves for loss and accuracy
- Per-class precision, recall and F1-score, and a confusion matrix
- Inference demonstration with confidence scores
- Saved model, prediction log and metrics

## Tech Stack
Python, TensorFlow / Keras, scikit-learn, NumPy, Pandas, Matplotlib, Seaborn

## Setup
```bash
git clone https://github.com/Ppoloju/image-classification.git
cd image-classification
pip install -r requirements.txt
jupyter notebook Task4_Image_Classification.ipynb
```
Alternatively, open the notebook in Google Colab, optionally choose a GPU runtime, and select Runtime, Run all.

## Architecture and Hyperparameters
| Item | Setting |
|---|---|
| Architecture | Two blocks of [2 x Conv 3x3, BatchNorm, ReLU, MaxPool, Dropout 0.25] with 32 and 64 filters, then Dense 128 with Dropout 0.4 and a 10-way Softmax |
| Optimiser | Adam, learning rate 0.001, halved when validation loss stops improving |
| Loss | Sparse categorical cross-entropy |
| Batch size and maximum epochs | 128 and 10, with early stopping (patience 3) |
| Data split | 54,000 train, 6,000 validation (stratified), 10,000 test |
| Input scaling | Pixels divided by 255 and given a channel dimension |

## Results
| Metric | Value |
|---|---|
| Test accuracy | 91.94% |
| Macro F1-score | 0.9198 |
| Number of parameters | 468,394 |
| Weakest class | Shirt (F1: 0.7659) |
| Most frequent confusion | T-shirt/top predicted as Shirt: 110 images |

### Sample prediction log
Copy a few rows from `artifacts/prediction_log_first50.csv`.

| true_label | predicted_label | confidence | correct |
|---|---|---|---|
| Ankle boot | Ankle boot | 0.9999 | True |
| Pullover | Pullover | 0.9997 | True |
| Trouser | Trouser | 1.0000 | True |
| Trouser | Trouser | 1.0000 | True |
| Shirt | Shirt | 0.9938 | True |

## Visualisations
| | |
|---|---|
| ![Training curves](figures/04_training_curves.png) | ![Confusion matrix](figures/06_confusion_matrix.png) |
| ![Sample predictions](figures/07_sample_predictions.png) | ![Per-class metrics](figures/05_per_class_metrics.png) |

## Repository Structure
```
Task4_Image_Classification.ipynb   Executed notebook with outputs
figures/                           Charts: class balance, normalisation, curves, confusion matrix, predictions
artifacts/                         Saved model, metrics, classification report and prediction log
requirements.txt                   Python dependencies
README.md
LICENSE
```

## Limitations
The images are small, grayscale and centred, so photographs of real clothing would need extra preprocessing. A single train and validation split was used, and the results come from one training run.

## Credits
Fashion-MNIST by Zalando Research (MIT licence).

## License
MIT
