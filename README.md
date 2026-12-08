# Handwritten Digit Recognition (MLP vs. CNN on MNIST)

A deep learning image classification project comparing a **Multi-Layer Perceptron (MLP)** and **Convolutional Neural Networks (CNNs)** with data augmentation to classify handwritten digits (0–9) using `mnist1.5k.csv`.

## Key Steps
- **Exploratory Data Analysis:** Verified 1,500 grayscale images (`28×28` pixels, values `0–255`) with 0 missing values and 0 duplicates, and visualized class counts, sample/average digits, and pixel intensity distributions.
- **Preprocessing:** Normalized pixel intensities to `[0, 1]`, reshaped inputs to `(28, 28, 1)`, and performed a stratified 70/15/15 train-validation-test split (1,049 train, 226 validation, 225 test).
- **Models & Regularization:** Trained a baseline 3-layer MLP (`128 → 64 → 10`) alongside a 4-layer CNN (`32` and `64` filter blocks with `MaxPooling2D` and `Dropout`) using Adam, `EarlyStopping`, and `ReduceLROnPlateau`.
- **Data Augmentation & Error Analysis:** Built an augmented CNN (`RandomRotation`, `RandomZoom`, `RandomTranslation`), plotted training curves, confusion matrix, per-class accuracies, and inspected the 7 misclassified test digits.

## Results (Test Set)
- **Baseline MLP:** Accuracy: **88.00%**
- **CNN:** Accuracy: **96.89%** | Macro & Weighted F1: **0.97** (218/225 correct)
- **CNN with Augmentation:** Reached **96.46%** peak validation accuracy with reduced overfitting

## Tech Stack
Python, NumPy, Pandas, TensorFlow / Keras, Scikit-learn, Matplotlib, Seaborn

## Run
Place `mnist1.5k.csv` in the project folder and run the notebook in Jupyter Notebook or Google Colab.
```[cite: 9]
