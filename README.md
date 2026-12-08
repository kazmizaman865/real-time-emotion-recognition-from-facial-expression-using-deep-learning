# Real-Time Emotion Recognition Using Deep Learning

A real-time facial emotion recognition system built with TensorFlow/Keras and OpenCV. It detects faces from a webcam feed and classifies each face into one of seven emotions:

- Angry
- Disgust
- Fear
- Happy
- Neutral
- Sad
- Surprise

## Model Details

- Input size: `48 x 48` grayscale face image
- Architecture: 3 convolution blocks followed by a dense classifier
- Output: 7-class softmax prediction
- Loss: categorical cross-entropy
- Optimizer: Adam
- Dataset: FER2013
- Training images: 28,709
- Validation images: 7,178
- Notebook training: 50 epochs
- Recorded validation accuracy: approximately 58.86%

## Project Structure

```text
Real-time_emotion/
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
├── train.py
├── realtime_emotion.py
├── FYP-code (1).ipynb
└── data/
    └── fer2013/
        ├── train/
        │   ├── angry/
        │   ├── disgust/
        │   ├── fear/
        │   ├── happy/
        │   ├── neutral/
        │   ├── sad/
        │   └── surprise/
        └── test/
            ├── angry/
            ├── disgust/
            ├── fear/
            ├── happy/
            ├── neutral/
            ├── sad/
            └── surprise/
```

The dataset and trained model files are not included in this repository. Add them locally before training or realtime inference.

## Requirements

- Python 3.10 or 3.11
- A webcam for realtime detection
- Recommended: 8 GB RAM or more
- Optional: NVIDIA GPU and compatible TensorFlow GPU setup

## Installation

Create and activate a virtual environment:

```powershell
cd "D:\FYP Project\Real-time_emotion"
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks the activation script, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## Dataset Setup

Download the FER2013 dataset and arrange it as:

```text
data/fer2013/train/<emotion>/*.jpg
data/fer2013/test/<emotion>/*.jpg
```

Supported emotion folder names are:

```text
angry
disgust
fear
happy
neutral
sad
surprise
```

You can download FER2013 from Kaggle or use a compatible dataset mirror. Do not commit the raw dataset or generated model files unless you intentionally want to include them.

## Train the Model

```powershell
python train.py --train-dir "data\fer2013\train" --validation-dir "data\fer2013\test" --epochs 50 --batch-size 32 --output "emotion_model.keras"
```

Training options:

```powershell
python train.py --help
```

The training script:

- Resizes images to `48 x 48`
- Converts images to grayscale
- Applies realtime data augmentation
- Trains the CNN
- Saves the trained model
- Saves `training_history.png` and `confusion_matrix.png`

## Run Realtime Emotion Detection

```powershell
python realtime_emotion.py --model "emotion_model.keras" --camera 0
```

Press `q` to close the webcam window.

## Run the Existing Notebook

Open [FYP-code (1).ipynb](FYP-code%20%281%29.ipynb) in Jupyter or VS Code:

```powershell
pip install jupyter notebook ipykernel
python -m notebook
```

Update dataset paths and model filenames in the notebook before running it. The standalone Python scripts provide portable, command-line-friendly alternatives.

## Troubleshooting

**Webcam does not open**

- Confirm that another application is not using the camera.
- Try `--camera 1`.
- Allow Python or VS Code to access the webcam in Windows privacy settings.

**Model file not found**

- Train the model first or place your trained `.keras` or `.h5` model in the project directory.
- Pass its path using `--model`.

**Import or TensorFlow errors**

- Confirm that you are using Python 3.10 or 3.11.
- Recreate the virtual environment and reinstall `requirements.txt`.

## Responsible Use

Emotion recognition can be uncertain and may perform differently across ages, cultures, lighting conditions, and camera qualities. It should support—not replace—human judgment and should not be used for high-impact decisions.

## License

This project is released under the MIT License. See [LICENSE](LICENSE).