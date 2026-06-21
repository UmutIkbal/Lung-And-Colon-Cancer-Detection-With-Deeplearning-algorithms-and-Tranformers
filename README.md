# Lung Histopathology Image Classification

This project was prepared for the Pattern Recognition final assignment. It trains
and compares three deep learning models for lung histopathology image
classification:

- A custom Convolutional Neural Network (CNN)
- A compact Vision Transformer (ViT)
- A hybrid CNN + Transformer model

The goal is to classify microscopy images into three classes:

- `adenocarcinoma`
- `benign`
- `squamous_cell_carcinoma`

## What I Did

I implemented a complete PyTorch training pipeline for histopathology image
classification. The project loads images from class folders, applies image
preprocessing and augmentation, splits the dataset into training, validation, and
test sets, trains the selected model, and saves evaluation results.

The project includes:

- Dataset loading from local image folders
- Stratified train/validation/test splitting
- Image resizing, normalization, and training-time augmentation
- Three model architectures: CNN, ViT, and Hybrid CNN-Transformer
- Training with AdamW optimizer and cross-entropy loss
- Best-model checkpoint saving based on validation accuracy
- Test-set evaluation after training
- Classification report, confusion matrix, training curves, and summary output
- Optional comparison script for comparing the latest runs of each model

## Project Structure

```text
.
|-- train.py                    # Main training and evaluation script
|-- compare_results.py          # Creates a CSV comparison from saved summaries
|-- make_comparison_charts.py   # Generates final comparison charts
|-- make_hybrid_diagram.py      # Generates a hybrid model diagram
|-- requirements.txt            # Python dependencies
|-- src/
|   |-- config.py               # Dataset path, class names, image size, constants
|   |-- data.py                 # Dataset collection, PyTorch Dataset, data split
|   |-- metrics.py              # Reports, plots, summaries, confusion matrix
|   `-- models.py               # CNN, ViT, and Hybrid model definitions
`-- outputs/                    # Generated after running training scripts
```

## Dataset

The default dataset path is configured in `src/config.py`:

```text
C:\Users\uikba\OneDrive\Masaustu\dataset\lung_image_set
```

The code expects the dataset to contain folders with these names:

```text
adenocarcinoma
benign
squamous_cell_carcinoma
```

Supported image formats are:

```text
.jpg, .jpeg, .png, .bmp, .tif, .tiff
```

You can use another dataset location by passing `--data-root` when running
`train.py`.

## Installation

Install the required Python packages:

```powershell
pip install -r requirements.txt
```

If GPU training is needed, install the correct CUDA-supported PyTorch version
from the official PyTorch installation page.

## How It Works

1. `train.py` reads the selected command-line arguments.
2. Images are collected from the dataset directory.
3. The dataset is split with stratification into:
   - 70% training
   - 15% validation
   - 15% testing
4. Training images are resized to `224x224` and augmented with random horizontal
   flip, random vertical flip, and random rotation.
5. Validation and test images are resized and normalized without random
   augmentation.
6. The selected model is trained with cross-entropy loss and AdamW.
7. The best model checkpoint is saved when validation accuracy improves.
8. After training, the best checkpoint is loaded and evaluated on the test set.
9. Metrics, plots, and summaries are saved into the `outputs/` folder.

## Running the Project

Quick test run:

```powershell
python train.py --model cnn --epochs 1 --max-per-class 50
```

Train the CNN model:

```powershell
python train.py --model cnn --epochs 10
```

Train the Vision Transformer model:

```powershell
python train.py --model vit --epochs 10
```

Train the Hybrid CNN-Transformer model:

```powershell
python train.py --model hybrid --epochs 10
```

Useful optional arguments:

```powershell
python train.py --model hybrid --epochs 10 --batch-size 32 --lr 0.0003
python train.py --model cnn --data-root "C:\path\to\dataset" --output-dir outputs
python train.py --model vit --epochs 3 --max-per-class 100
```

## Outputs

Training creates files in the `outputs/` directory. Each run name includes the
model name and a timestamp.

Generated files include:

- `best_*.pt` - best model weights
- `history_*.csv` - epoch-by-epoch training and validation metrics
- `metrics_*.csv` - classification report for the test set
- `confusion_matrix_*.png` - confusion matrix plot
- `curves_*.png` - loss and accuracy curves
- `summary_*.json` - run summary with model, accuracy, timing, and checkpoint
  information

To create a comparison table from saved model summaries:

```powershell
python compare_results.py
```

This creates:

```text
outputs/model_comparison.csv
```

## Notes

The `outputs/` folder, virtual environments, and Python cache files are not
included in the submission to keep the project small. They can be recreated by
running the training commands above.
