# Webcam demo — CSE 455 Emotion Detection

Live demo: point the webcam at a face and the team's trained model predicts
one of the seven FER2013 emotions in real time, with confidence bars for all
seven classes.

## Run it (laptop)

```bash
pip install torch numpy "opencv-python<5" Pillow

# From the repo root. D's checkpoint is the best model (68.03% val):
python demo/webcam_demo.py --checkpoint checkpoints/best_resnet18_pretrained.pth

# Or demo another experiment:
python demo/webcam_demo.py --model cnn --checkpoint checkpoints/Experiment_A_best_baseline_cnn.pth
```

Put the checkpoint you want to demo in `checkpoints/` first (download it
from the team's shared Drive folder), or pass its path with `--checkpoint`.

Keys in the live window: **q** quit, **s** save a snapshot.

## Test without a webcam

```bash
python demo/webcam_demo.py --image my_photo.jpg --output annotated.jpg
```

This detects the face in the photo, predicts, prints all seven
probabilities, and saves the annotated image. Add `--no-display` on a
machine with no screen (it skips the preview window).

## How it works

- Face detection: OpenCV Haar cascade, largest face wins.
- Each face is cropped, converted to grayscale, and preprocessed exactly
  like the eval transforms in notebooks 01–04 (CNN: 48×48, normalize
  [0.5]; ResNet18: 224×224, 3 channels, ImageNet normalization).
- No torchvision needed: the ResNet18 in the script is plain `torch.nn`
  with the same state-dict keys, so the team's checkpoints load directly.
- Label order is alphabetical, matching `ImageFolder`:
  angry, disgust, fear, happy, neutral, sad, surprise.

## Troubleshooting

- `Checkpoint not found` — the file isn't at the path given. Download it
  from the shared Drive folder or pass `--checkpoint <path>`.
- `Checkpoint does not match` — the `--model` flag doesn't match the file
  (use `--model cnn` for Experiments A/B, `resnet18` for C/D).
- `Could not open webcam` — no camera, or another app is using it.
- `No face detected` — face the camera, move closer, or add light. The
  detector needs a roughly front-facing face at least ~60 px across.
