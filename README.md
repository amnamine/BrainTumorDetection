## Brain Tumor Detection Using CNN

Lightweight end-to-end workflow for classifying brain MRI scans (tumor vs. no tumor) with a convolutional neural network, including training and a Tkinter desktop app for single-image inference.

### Repository Contents
- `BrainTumorDetection_TrainCode.ipynb` — end-to-end training notebook (TensorFlow/Keras, data augmentations, dual-GPU via `MirroredStrategy`, evaluation, and model export to `.h5`).
- `brainmrigui.py` — Tkinter GUI that loads a trained Keras model (`brain.h5` by default) and predicts tumor presence for a selected MRI image.
- `BrainTumorDataset.zip` — local copy of the yes/no MRI dataset (unzip before training if you intend to use it locally).

### Requirements
- Python 3.9+ recommended
- Core libraries: `tensorflow` (GPU-capable if available), `numpy`, `pandas`, `matplotlib`, `seaborn`, `opencv-python`, `Pillow`, `tkinter` (ships with most Python installs)
- For notebook execution: Jupyter or Kaggle environment

Install (CPU example):
```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
pip install tensorflow numpy pandas matplotlib seaborn opencv-python pillow
```
For GPU, install the TensorFlow build that matches your CUDA/cuDNN setup.

### Dataset
- Expected structure: two folders, `yes/` (tumor) and `no/` (healthy) containing JPEG/PNG MRIs.
- Notebook default path: `/kaggle/input/brain-mri-images-for-brain-tumor-detection`. Update `dataset_path` in the notebook to your local path (e.g., the unzipped `BrainTumorDataset/`).

### Training (notebook)
1. Open `BrainTumorDetection_TrainCode.ipynb` in Jupyter/Kaggle.
2. Set `dataset_path` to your dataset root with `yes/` and `no/` subfolders.
3. Run all cells. Key steps:
   - Data split (train/val/test) with augmentation.
   - CNN with four Conv/MaxPool blocks and dense head, compiled inside `strategy.scope()` to enable multi-GPU when present.
   - Early stopping and learning-rate reduction callbacks.
   - Evaluation with accuracy, classification report, confusion matrix, and optional random-sample visualization.
4. Export the trained model: the notebook saves `brain_tumor_detector.h5`. Rename or copy it to `brain.h5` for the GUI, or adjust `MODEL_PATH` in `brainmrigui.py`.

### Running the Desktop App
1. Ensure a trained model file exists at `brain.h5` (or update `MODEL_PATH` in `brainmrigui.py`).
2. Activate your environment and run:
   ```bash
   python brainmrigui.py
   ```
3. Click **Load MRI Image** → select a `.jpg/.png/.jpeg` MRI → **Predict Tumor**. Confidence and class are displayed. Use **Reset** to clear and **Esc** to exit.

### How It Works
- Preprocessing: images resized to 224×224 RGB, scaled to `[0, 1]`.
- Model: Sequential CNN (Conv→MaxPool×4, Flatten, Dense 512, Dropout 0.5, sigmoid output) trained with `binary_crossentropy` and `adam`.
- Inference: single-image preprocessing mirrors training; prediction threshold at 0.5 for tumor vs. no tumor.

### Notes & Tips
- Keep training/validation/test splits stratified when changing data.
- If you see GPU memory issues, the notebook already enables memory growth; lower `BATCH_SIZE` if needed.
- To improve robustness, experiment with deeper architectures (e.g., transfer learning with EfficientNet/VGG) or balanced sampling if classes are skewed.


