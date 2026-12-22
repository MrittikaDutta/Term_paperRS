# Hyperspectral Image Classification Using Machine Learning and Deep Learning

## Overview

This project focuses on the classification of hyperspectral images using different machine learning and deep learning techniques. The **Indian Pines dataset** is used to evaluate the performance of supervised classification, dimensionality reduction, and unsupervised clustering approaches.

The project compares multiple algorithms under a common experimental setup, using the same training and testing split to ensure a fair comparison.

## Dataset

The project uses the Indian Pines hyperspectral dataset.

- **Total pixels:** 21,025
- **Spectral bands:** 200
- **Number of classes:** 16
- **Training data:** 10% of each class (with a minimum of 5 pixels per class)
- **Testing data:** Remaining labelled pixels

Two CSV files are required:

1. `indian_pines.csv` – Hyperspectral pixel data containing spectral band values and spatial coordinates.
2. `indian_pines_ground_truth.csv` – Ground-truth labels and class information.

Unlabelled pixels are assigned label `0`.

## Methodology

The project implements and evaluates the following approaches:

### 1. Support Vector Machine (SVM)

- Uses an RBF kernel.
- Applies feature standardization.
- Performs hyperparameter optimization using GridSearchCV.
- Tunes the regularization parameter (`C`) and kernel coefficient (`gamma`).
- Uses 3-fold stratified cross-validation.

### 2. Principal Component Analysis (PCA) + SVM

PCA is used for dimensionality reduction of the hyperspectral data.

- Standardizes the spectral features.
- Analyzes explained and cumulative variance.
- Visualizes principal component loadings and component images.
- Evaluates SVM classification using 5, 10, 20, 30, and 50 principal components.
- Uses 30 principal components for the main comparison.

### 3. Gaussian Mixture Model (GMM)

An unsupervised clustering approach based on Gaussian mixture distributions.

- Uses 20 PCA components.
- Implements 16 Gaussian components.
- Uses full covariance matrices.
- Applies the Hungarian algorithm to match clusters with ground-truth classes using training pixels.
- Evaluates clustering using ARI, NMI, Silhouette Score, and Davies-Bouldin Index.
- Uses the Bayesian Information Criterion (BIC) to investigate the optimal number of clusters.

### 4. Hierarchical Clustering

An unsupervised approach using agglomerative hierarchical clustering.

- Uses 20 PCA components.
- Applies Ward's linkage method.
- Constructs the clustering hierarchy using a random sample of 5,000 pixels.
- Generates 16 clusters.
- Assigns remaining pixels to their nearest cluster centroid.
- Visualizes the hierarchical structure using a dendrogram.

### 5. One-Dimensional Convolutional Neural Network (1D-CNN)

A deep learning approach that learns spectral features directly from hyperspectral pixel data.

Architecture:

- Three 1D convolutional layers.
- Batch normalization and ReLU activation.
- Max pooling layers.
- Fully connected classification layers.
- Dropout for regularization.
- Adam optimizer with weight decay.
- Cosine annealing learning rate scheduler.
- 200 training epochs.

The network classifies each pixel based on its spectral signature.

## Evaluation Metrics

All classification methods are evaluated using the same test set.

The following metrics are calculated:

| Metric | Description |
|---|---|
| Overall Accuracy (OA) | Percentage of correctly classified pixels |
| Average Accuracy (AA) | Mean recall across all classes |
| Precision | Mean class-wise precision |
| F1-Score | Mean class-wise F1-score |
| Cohen's Kappa | Agreement between predicted and actual labels |
| Training Time | Time required for model training |

For unsupervised clustering, additional metrics include:

- Adjusted Rand Index (ARI)
- Normalized Mutual Information (NMI)
- Silhouette Score
- Davies-Bouldin Index

## Technologies and Libraries

- Python
- NumPy
- Pandas
- Matplotlib
- SciPy
- Scikit-learn
- PyTorch

## Project Structure

```text
Indian-Pines-Classification/
│
├── indian_pines.csv
├── indian_pines_ground_truth.csv
├── models.ipynb
├── common.py
│
└── results/
    ├── PCA_variance.csv
    ├── PCA_variance.png
    ├── PCA_loadings.png
    ├── PCA_images.png
    ├── PCA_SVM_curve.csv
    ├── SVM_metrics.json
    ├── PCA30-SVM_metrics.json
    ├── GMM_metrics.json
    ├── Hierarchical_metrics.json
    ├── 1D-CNN_metrics.json
    ├── confusion matrices
    ├── classification maps
    └── additional visualizations
```

## Installation

Install the required dependencies:

```bash
pip install numpy pandas matplotlib scipy scikit-learn torch
```

## Execution

1. Download or place the Indian Pines CSV files in the project directory.
2. Ensure that `common.py` contains the shared setup, preprocessing, training, evaluation, and visualization functions defined in the notebook's first cell.
3. Open the Jupyter Notebook.
4. Execute the notebook cells in the following order:

   - Shared setup and utility functions
   - PCA and PCA-SVM
   - SVM
   - Gaussian Mixture Model
   - Hierarchical Clustering
   - 1D-CNN

5. The generated evaluation metrics, classification maps, confusion matrices, and plots will be saved automatically in the `results/` directory.

## Reproducibility

To maintain consistency across experiments:

- A fixed random seed of `0` is used.
- All methods use the same stratified training/testing split.
- Hyperparameter tuning is performed using training data only.
- The clustering-to-class mapping is determined using training pixels only.
- The same evaluation metrics are used for supervised classification methods.

## Objective

The primary objective is to investigate and compare traditional machine learning, dimensionality reduction, unsupervised clustering, and deep learning approaches for hyperspectral image classification, with particular emphasis on their classification performance and computational efficiency.
