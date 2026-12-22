# Audio Classification Using CNN

A deep learning project for environmental sound classification using a Convolutional Neural Network (CNN) and Log-Mel Spectrogram features.

The project uses the **UrbanSound8K dataset** and implements an end-to-end pipeline covering audio preprocessing, feature extraction, CNN model development, training, and evaluation.

## 1. Project Overview

Audio classification is the task of automatically identifying and categorizing sounds from audio signals.

The objective of this project is to develop a CNN-based system capable of classifying environmental sounds into 10 different categories.

### Objectives

- Explore and analyze the UrbanSound8K dataset.
- Implement an audio preprocessing pipeline using Librosa.
- Extract Log-Mel Spectrogram features from raw audio signals.
- Design and train a CNN model using PyTorch.
- Evaluate model performance using standard classification metrics.
- Analyze training behavior and classification errors.

### Dataset

This project uses [UrbanSound8K](https://urbansounddataset.weebly.com/urbansound8k.html), a dataset containing 8,732 labeled audio clips from 10 environmental sound classes.

The 10 classes are:

| Class ID | Sound Class      |
| -------- | ---------------- |
| 0        | air_conditioner  |
| 1        | car_horn         |
| 2        | children_playing |
| 3        | dog_bark         |
| 4        | drilling         |
| 5        | engine_idling    |
| 6        | gun_shot         |
| 7        | jackhammer       |
| 8        | siren            |
| 9        | street_music     |

The dataset is organized into 10 predefined folds.

## 2. System Architecture

The proposed system follows this pipeline:

**Audio Input → Preprocessing → Log-Mel Spectrogram → CNN → Classification**

### 2.1 Audio Preprocessing

Raw audio files are standardized before being passed to the CNN.

| Parameter              | Value          |
| ---------------------- | -------------- |
| Sample rate            | 16,000 Hz      |
| Audio channels         | Mono           |
| Audio duration         | 4 seconds      |
| Target waveform length | 64,000 samples |

Audio files longer than 4 seconds are truncated, while shorter files are zero-padded.

### 2.2 Log-Mel Spectrogram Extraction

Each standardized waveform is converted into a Log-Mel Spectrogram.

| Parameter           | Value |
| ------------------- | ----- |
| FFT size (`n_fft`)  | 1024  |
| Hop length          | 320   |
| Mel bins (`n_mels`) | 64    |
| Power               | 2.0   |

The resulting feature representation has the shape:

`[1, 64, 201]`

The additional dimension represents the input channel required by the 2D CNN.

### 2.3 CNN Architecture

The CNN consists of three convolutional blocks followed by a classification head.

Each convolutional block contains:

- Conv2D
- Batch Normalization
- ReLU activation
- Max Pooling

The number of feature channels increases progressively:

`1 → 16 → 32 → 64`

The classification head consists of:

- Adaptive Average Pooling
- Flatten
- Dropout (0.3)
- Fully Connected Layer (10 output classes)

The model contains **24,058 trainable parameters**.

## 3. Training Configuration

The model is implemented using PyTorch.

| Parameter               | Value            |
| ----------------------- | ---------------- |
| Optimizer               | Adam             |
| Loss function           | CrossEntropyLoss |
| Batch size              | 32               |
| Learning rate           | 0.001            |
| Maximum epochs          | 30               |
| Early stopping patience | 7                |
| Random seed             | 42               |
| Number of classes       | 10               |

### Dataset Splitting

The predefined UrbanSound8K folds are used as follows:

| Dataset split | Folds    | Samples |
| ------------- | -------- | ------: |
| Training      | Fold 1–8 |   7,079 |
| Validation    | Fold 9   |     816 |
| Testing       | Fold 10  |     837 |

The best model checkpoint is selected based on the lowest validation loss.

Early stopping is used to stop training when the validation loss does not improve for the specified patience period.

## 4. Experimental Results

The CNN baseline achieves the following results on the held-out test set (Fold 10).

| Evaluation Metric | Result |
| ----------------- | -----: |
| Test Accuracy     | 69.89% |
| Macro-F1          | 71.71% |
| Weighted-F1       | 69.61% |
| Test Samples      |    837 |

### 4.1 Learning Curves

The training history is recorded for each epoch, including training loss, validation loss, training accuracy, and validation accuracy.

![CNN Learning Curves](outputs/figures/fig_learning_curves.png)

The lowest validation loss (0.7845) was reached at epoch 18, where validation accuracy was 74.51%. Training stopped early at epoch 25.

### 4.2 Confusion Matrix

The confusion matrix provides an overview of correct and incorrect predictions across the 10 sound classes.

![CNN Confusion Matrix](outputs/figures/fig_confusion_matrix.png)

### 4.3 Classification Analysis

Some observations from the test results:

- `gun_shot` achieves the highest F1-score of 91.43%, with a recall of 100%.
- `drilling` achieves a balanced precision and recall of 80%.
- `car_horn` achieves a high precision of 95.65%, but its recall is 66.67%.
- `street_music` has the lowest F1-score of 54.17%, indicating difficulty in recognizing this class.
- The largest confusions are `jackhammer` → `engine_idling` (33 of 96 clips), `street_music` → `children_playing` (32 of 100) and `street_music` → `siren` (20 of 100).

These results show that the CNN can learn meaningful audio representations, although its generalization performance still has room for improvement.

## 5. Repository Structure

```text
Audio_Classfication/
├── assets/                     # Diagrams and illustrations
├── figures/                    # One script per report figure + run_all.py
├── learning/                   # Supporting learning exercises
├── outputs/
│   ├── checkpoints/
│   │   └── best_cnn.pth        # Trained model (epoch 18)
│   ├── figures/                # Generated figures
│   └── reports/
│       ├── cnn_test_report.txt
│       ├── confusion_matrix.csv
│       └── training_history.json
├── reports/                    # Slides, weekly notes and drafts
├── src/
│   ├── config.py               # Project configuration
│   ├── inspect_dataset.py      # Dataset integrity checks
│   ├── eda.py                  # Exploratory data analysis
│   ├── preprocess.py           # Audio preprocessing
│   ├── dataset.py              # PyTorch Dataset
│   ├── data.py                 # DataLoader construction
│   ├── cnn.py                  # CNN architecture
│   ├── train.py                # Model training
│   ├── evaluate.py             # Model evaluation
│   ├── predict.py              # Classify a single audio file
│   ├── plot_history.py         # Learning curve visualization
│   ├── utils.py                # Reproducibility utilities
│   └── test_*.py               # Pipeline and configuration checks
├── requirements.txt
├── spec.py                     # Audio signal visualization
└── README.md
```

## 6. Installation and Usage

All commands are run from the repository root.

### Quick Start (no dataset required)

The trained checkpoint is included, so after installing the dependencies (steps 6.1–6.3) you can classify your own audio file:

```bash
python -m src.predict path/to/audio.wav
```

It prints the three most likely classes with their probabilities. Only the first 4 seconds of the file are used, and the model always chooses among the 10 classes above, even for unrelated sounds.

### 6.1 Clone the Repository

```bash
git clone https://github.com/quanghung4dhh/Audio_Classfication.git

cd Audio_Classfication
```

### 6.2 Create a Virtual Environment

```bash
python3 -m venv .venv

source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

### 6.3 Install Dependencies

```bash
pip install --upgrade pip

pip install -r requirements.txt
```

PyTorch should be installed with a build compatible with your CPU or CUDA environment. Refer to the [official PyTorch installation guide](https://pytorch.org/get-started/locally/).

### 6.4 Prepare the Dataset

Download UrbanSound8K from:

https://urbansounddataset.weebly.com/urbansound8k.html

Extract the dataset into the repository root directory.

The expected structure is:

```text
Audio_Classfication/
│
└── archive/
    ├── UrbanSound8K.csv
    ├── fold1/
    ├── fold2/
    ├── fold3/
    ├── fold4/
    ├── fold5/
    ├── fold6/
    ├── fold7/
    ├── fold8/
    ├── fold9/
    └── fold10/
```

The dataset is not included in this repository. Make sure the metadata file and all 10 fold directories are available before running the project.

### 6.5 Inspect the Dataset

```bash
python -m src.inspect_dataset
```

### 6.6 Run Exploratory Data Analysis

```bash
python -m src.eda
```

Generated figures are saved in:

`outputs/figures/`

### 6.7 Train the CNN Model

> Training overwrites the committed `outputs/checkpoints/best_cnn.pth` and `training_history.json`.

```bash
python -m src.train
```

The training process automatically:

- Initializes the CNN model.
- Trains using the training set.
- Evaluates performance on the validation set after each epoch.
- Saves the best checkpoint based on validation loss.
- Applies early stopping.
- Records training history in JSON format.

Generated files:

```text
outputs/
├── checkpoints/
│   └── best_cnn.pth
│
└── reports/
    └── training_history.json
```

### 6.8 Evaluate the Model

Requires the dataset. It uses the included checkpoint, or your own after training:

```bash
python -m src.evaluate
```

The evaluation script loads the best checkpoint and evaluates the model on Fold 10.

It generates:

- Accuracy
- Macro-F1
- Weighted-F1
- Classification report
- Confusion matrix

### 6.9 Plot Learning Curves

```bash
python -m src.plot_history
```

### 6.10 Run Pipeline Checks

```bash
python -m src.test_config
python -m src.test_dataloader   # requires the dataset
python -m src.test_history
```

### 6.11 Reproduce the Report Figures

```bash
python figures/run_all.py                # all figures
python figures/fig_learning_curves.py    # or one at a time
```

Figures are written to `outputs/figures/`.

| Figure                       | Script (in `figures/`)      | Output file                  | Data needed                             |
| ---------------------------- | --------------------------- | ---------------------------- | --------------------------------------- |
| System block diagram         | `fig_system_block.py`       | `fig_system_block.png`       | None                                    |
| CNN block diagram            | `fig_cnn_arch.py`           | `fig_cnn_arch.png`           | None                                    |
| Class distribution           | `fig_class_distribution.py` | `fig_class_distribution.png` | None (reads the dataset CSV if present) |
| Waveform, FFT, STFT, Log-Mel | `fig_logmel_example.py`     | `fig_logmel_example.png`     | Dataset or `--audio file.wav`           |
| Learning curves              | `fig_learning_curves.py`    | `fig_learning_curves.png`    | `training_history.json` (included)      |
| Confusion matrix             | `fig_confusion_matrix.py`   | `fig_confusion_matrix.png`   | `confusion_matrix.csv` (included)       |

- `--paper` (learning curves, confusion matrix) writes a smaller `*_paper.png` version for a two-column layout.
- `--recompute` (confusion matrix) re-runs the model on Fold 10; this needs the dataset.
- **Without the dataset**, `fig_logmel_example.py` draws a synthetic demo signal and overwrites the committed `fig_logmel_example.png`. `run_all.py` does the same. Restore it with `git checkout -- outputs/figures/fig_logmel_example.png`.
- The Log-Mel analysis figure uses the file's original sample rate and different STFT settings from the training pipeline; it is for illustration only.

## 7. Technologies Used

| Technology   | Purpose                              |
| ------------ | ------------------------------------ |
| Python       | Main programming language            |
| PyTorch      | CNN implementation and training      |
| Librosa      | Audio loading and feature extraction |
| NumPy        | Numerical computation                |
| Pandas       | Dataset metadata processing          |
| Matplotlib   | Data visualization                   |
| scikit-learn | Model evaluation metrics             |
| SoundFile    | Audio file inspection                |

## 8. Limitations and Future Work

This project focuses on developing and evaluating a CNN baseline for environmental sound classification.

Current limitations include:

- Classification performance varies across sound classes.
- The model is evaluated using one predefined train/validation/test fold configuration.
- The system has not been optimized for real-time or embedded deployment.
- Generalization to audio recordings outside UrbanSound8K has not been systematically evaluated.

Potential future improvements include:

- Data augmentation techniques.
- CNN architecture optimization.
- Transfer learning with pretrained audio models.
- Self-Supervised Learning (SSL) approaches such as BEATs.
- Real-time audio classification and embedded deployment.

These directions are proposed as future work and are not part of the current implementation.

## 9. References

1. Salamon, J., Jacoby, C., & Bello, J. P. (2014). A Dataset and Taxonomy for Urban Sound Research. _Proceedings of the ACM International Conference on Multimedia_. https://doi.org/10.1145/2647868.2655045

2. Doshi, K. (2021). Audio Deep Learning Made Simple: Sound Classification, Step-by-Step.

3. Zaman, K., et al. (2023). A Survey of Audio Classification Using Deep Learning. _IEEE Access_.

4. PyTorch Documentation. https://pytorch.org/docs/

5. Librosa Documentation. https://librosa.org/doc/latest/

6. Scikit-learn Documentation. https://scikit-learn.org/stable/

---

**Project:** Audio Classification Using CNN  
**Dataset:** UrbanSound8K  
**Framework:** PyTorch  
**Scope:** CNN Baseline
