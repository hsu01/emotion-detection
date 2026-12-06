"""Live webcam demo — CSE 455 Emotion Detection.

Opens the webcam, finds the largest face in each frame, and classifies it
into one of the seven FER2013 emotions with the team's trained model.

    python demo/webcam_demo.py --checkpoint checkpoints/best_resnet18_pretrained.pth
    python demo/webcam_demo.py --model cnn --checkpoint checkpoints/Experiment_A_best_baseline_cnn.pth
    python demo/webcam_demo.py --image my_photo.jpg --output annotated.jpg   # test without a webcam

Controls in the live window:  q = quit,  s = save a snapshot.

Setup (laptop):
    pip install torch numpy "opencv-python<5" Pillow
    # put the checkpoint you want to demo in checkpoints/ (D's is the best:
    # best_resnet18_pretrained.pth, 68.03% validation accuracy)

Notes:
- The models were trained on grayscale faces, so each detected face is
  converted to grayscale before inference, exactly like the eval transforms
  in notebooks 01-04 (CNN: 48x48, normalize [0.5]; ResNet18: 224x224,
  3 channels, ImageNet normalization).
- No torchvision dependency: the ResNet18 below is a plain torch.nn
  implementation whose state-dict keys match torchvision's, so the team's
  checkpoints load directly.
- Face detection uses OpenCV's Haar cascade, which needs OpenCV 4.x
  (OpenCV 5 removed it) — that's why setup pins `opencv-python<5`.
- Label order is alphabetical, matching ImageFolder:
  0=angry, 1=disgust, 2=fear, 3=happy, 4=neutral, 5=sad, 6=surprise.
"""

import argparse
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

CLASS_NAMES = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

DEFAULT_CHECKPOINT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'checkpoints', 'best_resnet18_pretrained.pth',
)


# ---------------------------------------------------------------- models
class BaselineCNN(nn.Module):
    """3-block CNN from notebook 01 (Experiments A/B). Input: 1x48x48."""

    def __init__(self, num_classes=7, dropout_p=0.5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32),
            nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64),
            nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128),
            nn.ReLU(inplace=True), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(128 * 6 * 6, 256), nn.ReLU(inplace=True),
            nn.Dropout(dropout_p), nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_planes, planes, 1, stride, bias=False),
                nn.BatchNorm2d(planes))

    def forward(self, x):
        identity = self.downsample(x)
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += identity
        return torch.relu(out)


class ResNet18(nn.Module):
    """ResNet18 with a 7-class head (Experiments C/D). State-dict keys
    match torchvision's resnet18, so the team's checkpoints load directly."""

    def __init__(self, num_classes=7):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.layer1 = self._layer(64, 64, 2, 1)
        self.layer2 = self._layer(64, 128, 2, 2)
        self.layer3 = self._layer(128, 256, 2, 2)
        self.layer4 = self._layer(256, 512, 2, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)

    def _layer(self, in_p, p, n, s):
        layers = [BasicBlock(in_p, p, s)]
        for _ in range(1, n):
            layers.append(BasicBlock(p, p, 1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = torch.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        return self.fc(torch.flatten(x, 1))


# ---------------------------------------------------------------- helpers
def load_model(checkpoint_path, model_type):
    """Load a team checkpoint (a dict with 'model_state_dict') into the
    matching architecture. Returns (model, checkpoint info dict)."""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}\n"
            "Put the .pth file there, or pass its location with --checkpoint.")
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    state = ckpt['model_state_dict'] if isinstance(ckpt, dict) and 'model_state_dict' in ckpt else ckpt
    model = ResNet18(num_classes=7) if model_type == 'resnet18' else BaselineCNN(num_classes=7)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"Checkpoint does not match a {model_type} model.\n"
            f"Missing keys: {missing}\nUnexpected keys: {unexpected}\n"
            "Did you pass the right --model for this checkpoint?")
    model.eval()
    info = {k: ckpt.get(k) for k in ('epoch', 'val_acc') if isinstance(ckpt, dict)}
    return model, info


def preprocess_face(face_pil, model_type):
    """Replicate the eval transform from notebooks 01-04 for one cropped
    face (PIL grayscale image) -> torch tensor on CPU."""
    if model_type == 'cnn':
        img = face_pil.resize((48, 48))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = (arr - 0.5) / 0.5
        return torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
    img = face_pil.resize((224, 224))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = np.stack([arr, arr, arr], axis=-1)  # grayscale -> 3 channels
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


@torch.no_grad()
def predict(model, face_pil, model_type):
    """Return (predicted emotion, confidence, 7-class probabilities)."""
    x = preprocess_face(face_pil, model_type)
    probs = torch.softmax(model(x), dim=1)[0].numpy()
    idx = int(probs.argmax())
    return CLASS_NAMES[idx], float(probs[idx]), probs


def detect_faces(gray_frame, cascade):
    """Largest face first. Sensitive enough for small faces in photos as
    well as normal webcam frames (faces are usually much larger there)."""
    faces = cascade.detectMultiScale(
        gray_frame, scaleFactor=1.05, minNeighbors=4, minSize=(30, 30))
    return sorted(faces, key=lambda b: b[2] * b[3], reverse=True)


def draw_overlay(frame, box, label, conf, probs, fps=None):
    """Draw the face box and prediction on the frame, and put the
    seven probability bars in a panel below it (never over the face)."""
    x, y, w, h = [int(v) for v in box]
    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 0), 2)
    text = f'{label} {conf:.0%}'
    cv2.putText(frame, text, (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 0), 2)
    if fps is not None:
        cv2.putText(frame, f'{fps:.0f} fps', (10, frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    # Probability panel below the frame.
    panel_h = 25 + 22 * len(CLASS_NAMES)
    panel = np.full((panel_h, frame.shape[1], 3), 30, dtype=np.uint8)
    for i, name in enumerate(CLASS_NAMES):
        yy = 22 + i * 22
        cv2.putText(panel, f'{name:9s}', (10, yy + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.rectangle(panel, (100, yy - 4), (panel.shape[1] - 10, yy + 8),
                      (60, 60, 60), -1)
        bar_w = int((panel.shape[1] - 110) * probs[i])
        cv2.rectangle(panel, (100, yy - 4), (100 + bar_w, yy + 8),
                      (0, 200, 0), -1)
        cv2.putText(panel, f'{probs[i]:.0%}', (panel.shape[1] - 45, yy + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return np.vstack([frame, panel])


def crop_face(frame, box, margin=0.10):
    """Crop the detected face (with a small margin) as a grayscale PIL image."""
    x, y, w, h = [int(v) for v in box]
    mx, my = int(w * margin), int(h * margin)
    x0, y0 = max(x - mx, 0), max(y - my, 0)
    x1, y1 = min(x + w + mx, frame.shape[1]), min(y + h + my, frame.shape[0])
    gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    return Image.fromarray(gray)


# ---------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description='CSE 455 live emotion demo.')
    parser.add_argument('--checkpoint', default=DEFAULT_CHECKPOINT,
                        help='Path to a team .pth checkpoint.')
    parser.add_argument('--model', choices=['resnet18', 'cnn'], default='resnet18',
                        help='resnet18 for Experiments C/D, cnn for A/B.')
    parser.add_argument('--camera', type=int, default=0, help='Webcam index.')
    parser.add_argument('--image', default=None,
                        help='Test on a photo instead of the webcam.')
    parser.add_argument('--output', default=None,
                        help='Where to save the annotated image (with --image) '
                             'or snapshots (live mode, with --no-display).')
    parser.add_argument('--no-display', action='store_true',
                        help='Headless mode: do not open a window.')
    args = parser.parse_args()

    try:
        model, info = load_model(args.checkpoint, args.model)
    except (FileNotFoundError, RuntimeError) as e:
        print(f'ERROR: {e}', file=sys.stderr)
        return 1
    print(f"Loaded {args.model} checkpoint: {args.checkpoint}")
    if info:
        print('Checkpoint info:', info)

    cascade_path = os.path.join(cv2.data.haarcascades,
                                'haarcascade_frontalface_default.xml')
    cascade = cv2.CascadeClassifier(cascade_path)
    if cascade.empty():
        print('ERROR: could not load the Haar face detector.', file=sys.stderr)
        return 1

    # --- single-image test mode (no webcam needed) ---
    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            print(f'ERROR: could not read image: {args.image}', file=sys.stderr)
            return 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detect_faces(gray, cascade)
        if not faces:
            print('No face detected in this image.')
            return 0
        face_pil = crop_face(frame, faces[0])
        label, conf, probs = predict(model, face_pil, args.model)
        print(f'Prediction: {label} ({conf:.1%})')
        for name, p in zip(CLASS_NAMES, probs):
            print(f'  {name:9s} {p:.1%}')
        out = draw_overlay(frame.copy(), faces[0], label, conf, probs)
        out_path = args.output or 'annotated.jpg'
        cv2.imwrite(out_path, out)
        print(f'Annotated image saved to {out_path}')
        if not args.no_display:
            cv2.imshow('Emotion demo — press any key to close', out)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return 0

    # --- live webcam mode ---
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f'ERROR: could not open webcam {args.camera}. '
              'Check that a camera is connected and not in use by another app.',
              file=sys.stderr)
        return 1
    print("Webcam open. Press 'q' to quit, 's' to save a snapshot.")
    prev_time = time.time()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print('ERROR: failed to read a frame from the webcam.', file=sys.stderr)
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detect_faces(gray, cascade)
            fps = 1.0 / max(time.time() - prev_time, 1e-6)
            prev_time = time.time()
            if faces:
                face_pil = crop_face(frame, faces[0])
                label, conf, probs = predict(model, face_pil, args.model)
                frame = draw_overlay(frame, faces[0], label, conf, probs, fps=fps)
            else:
                cv2.putText(frame, 'No face detected', (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            if args.no_display:
                out_path = args.output or 'webcam_frame.jpg'
                cv2.imwrite(out_path, frame)
                print(f'Saved one frame to {out_path} (headless mode).')
                break
            cv2.imshow('CSE 455 Emotion Detection — q to quit, s to snapshot', frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key == ord('s'):
                snap = args.output or f'snapshot_{int(time.time())}.jpg'
                cv2.imwrite(snap, frame)
                print(f'Snapshot saved to {snap}')
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == '__main__':
    sys.exit(main())
