# Real-time Facial Expression Demo

A webcam demonstration of face detection and seven facial-expression label predictions using OpenCV and a TensorFlow/Keras CNN. This is an educational prototype, not a validated commercial product or a reliable measure of a person's internal emotional state.

## What it does

1. OpenCV finds face regions in each webcam frame with its Haar cascade detector.
2. Each face is converted to grayscale, resized to 48 x 48 pixels, and normalized.
3. A trained CNN returns scores for **angry, disgust, fear, happy, neutral, sad,** and **surprise**.
4. The webcam window shows the top label and its model score. Press **q** to close it.

The score is the model's relative output, not a calibrated probability or a measure of certainty.

## Project contents

```text
realtime_emotion.py    Webcam demo
train.py               Training and evaluation plots
requirements.txt       Python dependencies
data/README.md         Dataset folder instructions
emotion_model.keras    Optional local model (ignored by Git)
data/                  Dataset (ignored by Git)
```

This repository contains the scripts, not the training dataset or model weights. A fresh checkout needs a trained model before running the webcam demo. Keep the model artifact with your demo package or provide its path with `--model`. Model and dataset rights depend on their sources and are not covered by the code license.

## Requirements

- Python 3.10 or 3.11
- A webcam for live inference
- Several GB of RAM; training time depends on hardware

## Install (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that terminal, then activate the environment again.

## Prepare FER2013

Place the image files in class-named folders under `data/fer2013`:

```text
data/fer2013/train/<emotion>/*.jpg
data/fer2013/test/<emotion>/*.jpg
```

Folder names must be lowercase `angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, and `surprise`. The scripts resize images and convert them to grayscale, so source image dimensions and color mode can vary. Obtain the dataset from a source whose terms permit your intended use; this repository does not redistribute it.

## Train

```powershell
python train.py --train-dir data/fer2013/train --validation-dir data/fer2013/test --epochs 50 --batch-size 32 --output emotion_model.keras
```

Run `python train.py --help` to see available options. Training saves the model at the selected output path and writes `training_history.png` and `confusion_matrix.png` beside it. The default script uses the provided `test` directory for validation; for a rigorous final evaluation, reserve a separate test split and do not use it to tune training choices.

Training produces validation metrics and plots for that run. Report measured results, dataset split, and evaluation conditions when presenting the project; do not treat dataset performance as accuracy on webcam users.

## Run the webcam demo

```powershell
python realtime_emotion.py --model emotion_model.keras --camera 0
```

`--camera` selects the OpenCV camera index. Set `--confidence` to a value from `0` to `1` to display `Unknown` below that score, for example:

```powershell
python realtime_emotion.py --model emotion_model.keras --camera 0 --confidence 0.60
```

Use `python realtime_emotion.py --help` for options. Camera access is local to this script; frames are not saved or sent over a network.

## Troubleshooting

- **Model not found:** train a model or provide its path with `--model`.
- **Camera will not open:** close other camera apps, check operating-system camera permissions, or try `--camera 1`.
- **Missing dataset/classes:** check that both folders contain all seven lowercase class directories and images.
- **TensorFlow install errors:** use a supported Python version and install into a clean virtual environment.

## Limitations and responsible use

Facial-expression labels are not ground truth about a person's feelings. Predictions can be wrong and can vary with lighting, pose, occlusion, image quality, and the dataset's demographic and cultural coverage. Do not use this prototype for hiring, education, healthcare, policing, access decisions, or other high-impact decisions. Obtain informed consent before analyzing anyone, and avoid retaining or sharing face images without a clear lawful basis and purpose.

This repository is a research/education demo. It is not market-ready. Before offering a product, define a narrow use case, validate performance with representative participants and independent data, document model and dataset provenance, and complete privacy, security, consent, accessibility, and applicable legal reviews.

## License

The project code is released under the MIT License; see [LICENSE](LICENSE). Dataset and pretrained model rights are separate and depend on their respective sources.
