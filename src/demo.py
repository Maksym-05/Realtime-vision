"""Live demo: camera -> MediaPipe -> fatigue / posture decision -> alert.

    python -m src.demo --source webcam                      # live camera
    python -m src.demo --source my_video.mp4                # recorded video
    python -m src.demo --source folder_with_images          # images (any key = next)
    --fatigue-model mlp | cnn | cnn_lstm | threshold        # which model decides about fatigue

Fatigue models:
  mlp        face features + MLP          (checkpoints/fatigue_mlp_best.pt)
  cnn        CNN on both eye crops        (checkpoints/eyes_cnn_best.pt)
  cnn_lstm   CNN + LSTM on last N faces   (checkpoints/fatigue_cnn_lstm_best.pt)
  threshold  rule without learning: EAR / MAR thresholds
If the checkpoint is missing, the threshold rule is used.
Posture: MLP on body features, plus your normal sitting position saved with the [C] key.

Keys: [C] save your normal sitting position, [R] forget it, [L] show / hide landmarks, [Q] quit.
"""

import argparse
from collections import deque
from dataclasses import dataclass
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from src.config import load_config, resolve_path
from src.features import IMAGE_EXTS, LandmarkExtractor
from src.models import build_model

# --fatigue-model value -> checkpoint file written by src.train
FATIGUE_CHECKPOINTS = {
    "mlp": "fatigue_mlp_best.pt",
    "cnn": "eyes_cnn_best.pt",
    "cnn_lstm": "fatigue_cnn_lstm_best.pt",
}

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)  # CNN input normalization
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class Calibration:
    """The user's normal sitting position, saved with [C]. Posture is judged against it."""
    calibrated: bool = False
    face_x_base: float = 0.50       # normal face position (0..1 of the image width)
    face_y_base: float = 0.45       # normal face height position (0..1 of the image height)
    face_h_base: float = 0.30       # normal face size (bigger = closer to the screen)
    face_box_base: tuple = None     # normal face box, drawn in the demo
    neck_angle_base: float = 10.0   # normal neck angle (deg)


@dataclass
class Prediction:
    """What the demo shows for one frame."""
    fatigue_label: str            # DROWSY / AWAKE / NO FACE
    fatigue_prob: float           # smoothed probability of fatigue, 0..1
    posture_label: str            # GOOD / BAD POSTURE / NO POSE / CALIBRATE [C]
    posture_prob: float           # smoothed probability of bad posture, 0..1
    posture_detail: str           # reason, e.g. "FWD(Z)" = leaning forward
    fatigue_alert: bool
    posture_alert: bool
    calibrated: bool
    fatigue_method: str = "mlp"


def load_checkpoint(path, device):
    """Checkpoint dict, or None if the file does not exist."""
    if not path.exists():
        return None
    return torch.load(path, map_location=device, weights_only=False)


class FeatureModel:
    """MLP on features (fatigue or posture) loaded from a checkpoint. loaded=False if there is no file."""

    def __init__(self, ckpt_path, cfg, device):
        """Load the MLP and the feature normalization from a checkpoint (if the file exists)."""
        self.loaded = False  # True after the checkpoint is loaded
        self.device = device
        checkpoint = load_checkpoint(ckpt_path, device)
        if checkpoint is None:
            return

        task = checkpoint["task"]
        self.model = build_model(model_type=checkpoint["model_type"], task=task,
                                 input_dim=checkpoint["hparams"]["input_dim"],
                                 num_classes=cfg["datasets"][task]["num_classes"], cfg=cfg).to(device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        # The same normalization as in training (StandardScaler from the train set)
        self.mean = np.asarray(checkpoint["scaler_mean"], dtype=np.float32)
        self.scale = np.asarray(checkpoint["scaler_scale"], dtype=np.float32)  # standard deviation of every feature
        self.loaded = True

    @torch.no_grad()
    def predict_alert_prob(self, features):
        """Probability of class 1 (drowsy / bad posture) for one feature vector."""
        normalized = (features - self.mean) / (self.scale + 1e-8)  # same normalization as in training
        x = torch.tensor(normalized, dtype=torch.float32, device=self.device).unsqueeze(0)
        return float(torch.softmax(self.model(x), dim=1)[0, 1])


class ImageModel:
    """CNN or CNN + LSTM loaded from a checkpoint. loaded=False if there is no file."""

    def __init__(self, ckpt_path, cfg, device):
        """Load the CNN or CNN + LSTM from a checkpoint (if the file exists)."""
        self.loaded = False
        self.device = device
        self.model_type = None  # "cnn" or "cnn_lstm"
        self.image_size = 96    # input size used in training
        self.seq_len = 1        # frames per decision (CNN+LSTM only)
        checkpoint = load_checkpoint(ckpt_path, device)
        if checkpoint is None:
            return

        cfg = dict(cfg)
        cfg["_runtime"] = {"no_pretrained": True}  # weights come from the checkpoint, no download
        self.model_type = checkpoint["model_type"]
        self.model = build_model(model_type=self.model_type, task=checkpoint["task"],
                                 input_dim=0, num_classes=2, cfg=cfg).to(device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        self.image_size = int(checkpoint["hparams"].get("image_size", 96))  # input size used in training
        self.seq_len = int(checkpoint["hparams"].get("seq_len", 1))  # frames per decision (1 for the CNN)
        self.loaded = True

    @torch.no_grad()
    def predict_alert_prob(self, images):
        """CNN: images = both eyes (2, 3, H, W) -> average probability.
        CNN+LSTM: images = last frames (T, 3, H, W) -> probability for the sequence."""
        x = torch.tensor(images, dtype=torch.float32, device=self.device)
        if self.model_type == "cnn_lstm":
            x = x.unsqueeze(0)  # one sequence = batch of 1
        probs = torch.softmax(self.model(x), dim=1)[:, 1]
        return float(probs.mean())


def crop_for_cnn(frame_bgr, box, size):
    """Cut a box (x0, y0, x1, y1 as 0..1) out of the frame and prepare it for the CNN (3, size, size).
    Returns None if the box is too small."""
    import cv2

    height, width = frame_bgr.shape[:2]
    x0, y0, x1, y1 = int(box[0] * width), int(box[1] * height), int(box[2] * width), int(box[3] * height)  # box in pixels
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    crop = cv2.cvtColor(frame_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)  # cut out the box, BGR -> RGB
    crop = cv2.resize(crop, (size, size)).astype(np.float32) / 255.0  # resize and scale to 0..1
    crop = (crop - IMAGENET_MEAN) / IMAGENET_STD  # normalize like ImageNet
    return crop.transpose(2, 0, 1)  # (H, W, 3) -> (3, H, W) as PyTorch expects


def median_or(values, default):
    """Median of the list, or default if the list is empty."""
    return float(np.median(values)) if values else default


class Predictor:
    """Makes the fatigue and posture decision for every frame."""

    def __init__(self, cfg, fatigue_method="mlp"):
        """Load the models, read the thresholds and prepare the smoothing buffers."""
        self.cfg = cfg  # whole config.yaml
        self.settings = cfg["inference"]           # thresholds from config.yaml
        self.fatigue_method = fatigue_method
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # GPU if available
        checkpoint_dir = Path(cfg["paths"]["checkpoints_dir"])

        self.fatigue_model = self.load_fatigue_model(checkpoint_dir)  # model chosen with --fatigue-model
        self.posture_model = FeatureModel(checkpoint_dir / "posture_mlp_best.pt", cfg, self.device)  # MLP on body features

        # Last frames for CNN+LSTM, and last probabilities for smoothing (fewer false alarms)
        self.face_frames = deque(maxlen=max(1, getattr(self.fatigue_model, "seq_len", 1)))
        self.fatigue_history = deque(maxlen=self.settings.get("fatigue_smoothing_window", 6))  # last fatigue probabilities
        self.posture_history = deque(maxlen=self.settings.get("temporal_smoothing_window", 10))  # last posture probabilities
        self.calibration = Calibration()  # normal position, empty until [C]

    def load_fatigue_model(self, checkpoint_dir):
        """Model for the chosen fatigue method (not loaded if the checkpoint is missing)."""
        if self.fatigue_method in ("cnn", "cnn_lstm"):
            model = ImageModel(checkpoint_dir / FATIGUE_CHECKPOINTS[self.fatigue_method], self.cfg, self.device)
        elif self.fatigue_method == "mlp":
            model = FeatureModel(checkpoint_dir / FATIGUE_CHECKPOINTS["mlp"], self.cfg, self.device)
        else:  # "threshold": no model on purpose
            model = FeatureModel(checkpoint_dir / "__none__.pt", self.cfg, self.device)

        if self.fatigue_method != "threshold" and not model.loaded:
            print(f"[WARN] No checkpoint for --fatigue-model {self.fatigue_method} "
                  f"({FATIGUE_CHECKPOINTS.get(self.fatigue_method)}); "
                  "falling back to the EAR/MAR threshold rule.")
        return model

    def calibrate(self, samples):
        """Save the normal position from the last frames (medians, so single bad frames do not matter)."""
        faces = [s for s in samples if s.face_detected and s.face_box is not None]  # frames where a face was found
        if not faces:
            return False

        neck_angles = [s.neck_angle for s in faces  # only frames with visible shoulders
                       if s.pose_detected and s.shoulders_visible and s.neck_angle is not None]
        boxes = np.array([s.face_box for s in faces], dtype=np.float32)
        self.calibration = Calibration(
            calibrated=True,
            face_x_base=median_or([s.face_center_x for s in faces if s.face_center_x is not None], 0.50),
            face_y_base=median_or([s.face_center_y for s in faces if s.face_center_y is not None], 0.45),
            face_h_base=median_or([s.face_height for s in faces if s.face_height is not None], 0.30),
            face_box_base=tuple(float(v) for v in np.median(boxes, axis=0)),
            neck_angle_base=median_or(neck_angles, 10.0),
        )
        self.fatigue_history.clear()
        self.posture_history.clear()
        return True

    def reset_calibration(self):
        """Forget the saved normal position."""
        self.calibration = Calibration()
        self.fatigue_history.clear()
        self.posture_history.clear()

    def threshold_fatigue_prob(self, found):
        """Baseline without learning: eyes almost closed (low EAR) or mouth wide open (high MAR)."""
        ear = found.ear if found.ear is not None else 0.30  # typical open eye if missing
        mar = found.mar if found.mar is not None else 0.25
        eyes_closed = ear < self.settings["ear_alert_threshold"]  # eyes almost closed
        yawning = mar > self.settings["mar_yawn_threshold"]  # mouth wide open
        return 0.85 if (eyes_closed or yawning) else 0.15

    def image_fatigue_prob(self, found, frame_bgr):
        """Probability from the CNN (eye crops) or CNN+LSTM (last face crops). None if not possible yet."""
        size = self.fatigue_model.image_size  # CNN input size

        if self.fatigue_model.model_type == "cnn":
            if not found.eye_boxes:
                return None
            crops = [crop_for_cnn(frame_bgr, box, size) for box in found.eye_boxes]  # both eyes
            crops = [c for c in crops if c is not None]
            if not crops:
                return None
            return self.fatigue_model.predict_alert_prob(np.stack(crops))

        # CNN+LSTM: collect face crops until there are enough frames for one sequence
        if found.face_box is None:
            return None
        face = crop_for_cnn(frame_bgr, found.face_box, size)  # face crop of this frame
        if face is not None:
            self.face_frames.append(face)
        if len(self.face_frames) < self.face_frames.maxlen:
            return None
        return self.fatigue_model.predict_alert_prob(np.stack(self.face_frames))

    def compute_fatigue_prob(self, found, frame_bgr=None):
        """Smoothed fatigue probability (average of the last frames)."""
        if found.fatigue_features is None:
            return 0.0

        if isinstance(self.fatigue_model, ImageModel) and self.fatigue_model.loaded and frame_bgr is not None:
            prob = self.image_fatigue_prob(found, frame_bgr)
            if prob is None:  # not enough data in this frame: keep the last value
                return float(np.mean(self.fatigue_history)) if self.fatigue_history else 0.0
        elif isinstance(self.fatigue_model, FeatureModel) and self.fatigue_model.loaded:
            prob = self.fatigue_model.predict_alert_prob(found.fatigue_features)
        else:
            prob = self.threshold_fatigue_prob(found)

        self.fatigue_history.append(prob)
        return float(np.mean(self.fatigue_history))

    def face_box_posture(self, found):
        """Compare the face with the calibrated position. Returns (probability, reason).

        X = sideways tilt, Y = face lower than normal (slouching), Z = face bigger (leaning forward).
        """
        if not self.calibration.calibrated or found.face_box is None:
            return 0.15, "OK"

        tol_z = self.settings.get("calibration_face_scale_tol", 0.22)  # allowed size change (Z)
        tol_y = self.settings.get("calibration_head_drop_tol", 0.08)   # allowed drop (Y)
        tol_x = self.settings.get("calibration_horiz_tol", 0.14)       # allowed sideways shift (X)

        dx = abs((found.face_center_x or 0.5) - self.calibration.face_x_base)  # sideways shift
        dy = (found.face_center_y or 0.5) - self.calibration.face_y_base           # > 0 = head lower
        dz = (found.face_height or 0.3) / max(self.calibration.face_h_base, 1e-4) - 1.0  # > 0 = closer

        reasons = []  # why the posture is bad, e.g. FWD(Z)
        probability = 0.10  # probability of bad posture
        # The further over the limit, the higher the probability (max 0.95)
        if dz > tol_z:
            reasons.append("FWD(Z)")
            probability = max(probability, min(0.95, 0.74 + (dz - tol_z) * 1.2))
        if dy > tol_y:
            reasons.append("SLOUCH(Y)")
            probability = max(probability, min(0.95, 0.74 + (dy - tol_y) * 2.0))
        if dx > tol_x:
            reasons.append("TILT(X)")
            probability = max(probability, min(0.95, 0.74 + (dx - tol_x) * 1.8))
        return float(probability), (" ".join(reasons) if reasons else "OK")

    def body_posture(self, found, box_prob, box_reason):
        """Posture when the shoulders are visible: MLP (or neck angle rule) + calibration. (prob, reason)."""
        if self.posture_model.loaded:
            model_prob = self.posture_model.predict_alert_prob(found.posture_features)
        else:
            neck = found.neck_angle if found.neck_angle is not None else 10.0
            model_prob = 0.85 if neck > 22.0 else 0.15  # simple rule without a model: neck > 22 deg = bad

        if not self.calibration.calibrated:
            return model_prob, "ML"

        # After calibration: alert only when the user leaves the normal zone
        # or the neck angle grows by >= 20 deg over the normal one
        neck_change = (found.neck_angle or 0.0) - self.calibration.neck_angle_base  # how much the neck bent since calibration
        if box_reason != "OK":
            return max(box_prob, 0.75 * model_prob), box_reason
        if neck_change < 20.0:
            prob = min(model_prob, 0.35)
        else:
            prob = 0.5 * model_prob + 0.5 * min(0.95, 0.60 + (neck_change - 20.0) * 0.02)
        return prob, ("NECK" if prob >= 0.72 else "3D OK")

    def compute_posture_prob(self, found):
        """(smoothed probability, reason, can posture be judged at all?)."""
        box_prob, box_reason = self.face_box_posture(found)

        if found.pose_detected and found.shoulders_visible and found.posture_features is not None:
            prob, reason = self.body_posture(found, box_prob, box_reason)
            self.posture_history.append(prob)
            return float(np.mean(self.posture_history)), reason, True

        # Shoulders not visible: judge posture from the face box only (needs calibration)
        if found.face_detected and found.face_box is not None:
            if self.calibration.calibrated:
                self.posture_history.append(box_prob)
                return float(np.mean(self.posture_history)), f"Box:{box_reason}", True
            return 0.0, "Press [C] / Move Back", False
        return 0.0, "No Person", False

    def predict(self, found, frame_bgr=None):
        """Fatigue + posture decision for one frame. found = what MediaPipe found in it (FrameResult)."""
        fatigue_prob = self.compute_fatigue_prob(found, frame_bgr) if found.face_detected else 0.0
        posture_prob, posture_reason, posture_ok = self.compute_posture_prob(found)

        fatigue_alert = found.face_detected and fatigue_prob >= self.settings["drowsy_prob_threshold"]  # probability over the threshold = alert
        posture_alert = posture_ok and posture_prob >= self.settings["posture_prob_threshold"]

        if not posture_ok:
            posture_label = "CALIBRATE [C]" if found.face_detected else "NO POSE"
        else:
            posture_label = "BAD POSTURE" if posture_alert else "GOOD"

        if fatigue_alert:
            fatigue_label = "DROWSY"
        else:
            fatigue_label = "AWAKE" if found.face_detected else "NO FACE"

        return Prediction(
            fatigue_label=fatigue_label,
            fatigue_prob=fatigue_prob,
            posture_label=posture_label,
            posture_prob=posture_prob,
            posture_detail=posture_reason,
            fatigue_alert=fatigue_alert,
            posture_alert=posture_alert,
            calibrated=self.calibration.calibrated,
            fatigue_method=self.fatigue_method if self.fatigue_model.loaded else "threshold",
        )


# Colors in OpenCV order (blue, green, red)
RED = (60, 70, 240)
GREEN = (80, 210, 120)
YELLOW = (50, 200, 240)
CYAN = (220, 190, 50)
WHITE = (235, 240, 250)
GREY = (145, 160, 180)

METHOD_NAMES = {"mlp": "MLP", "cnn": "CNN", "cnn_lstm": "CNN+LSTM"}  # shown in the top bar


def put_text(frame, text, position, color, scale=0.55, thickness=2):
    """Write text on the frame."""
    cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)


def draw_boxes(frame, found, pred, calibration, cfg):
    """Draw the saved normal zone (cyan) and the current face box (green = OK, red = bad posture)."""
    height, width = frame.shape[:2]

    if calibration.calibrated and calibration.face_box_base is not None:
        tol_x = cfg["inference"]["calibration_horiz_tol"]  # allowed sideways shift
        tol_y = cfg["inference"]["calibration_head_drop_tol"]  # allowed drop of the head
        x0, y0, x1, y1 = calibration.face_box_base
        top_left = (max(0, int((x0 - tol_x) * width)), max(0, int((y0 - tol_y / 2) * height)))
        bottom_right = (min(width - 1, int((x1 + tol_x) * width)), min(height - 1, int((y1 + tol_y) * height)))
        cv2.rectangle(frame, top_left, bottom_right, CYAN, 1)
        put_text(frame, "Neutral Zone (X/Y)", (top_left[0], max(15, top_left[1] - 6)), CYAN, 0.42, 1)

    if found.face_box is not None:
        x0, y0, x1, y1 = found.face_box
        color = RED if pred.posture_alert else GREEN
        cv2.rectangle(frame, (int(x0 * width), int(y0 * height)), (int(x1 * width), int(y1 * height)), color, 2)
    return frame


def draw_panel(frame, found, pred, fps, message=""):
    """Info panel (top left) and a red alert bar (bottom) when something is wrong."""
    height, width = frame.shape[:2]

    # Half-transparent dark background for the text
    background = frame.copy()
    cv2.rectangle(background, (10, 10), (min(475, width - 10), 185), (20, 24, 33), -1)
    frame = cv2.addWeighted(background, 0.72, frame, 0.28, 0)

    fatigue_color = RED if pred.fatigue_alert else GREEN
    if pred.posture_label == "CALIBRATE [C]":
        posture_color = YELLOW
    elif pred.posture_alert:
        posture_color = RED
    else:
        posture_color = GREEN

    method = METHOD_NAMES.get(pred.fatigue_method, "Rule")  # model name shown on screen
    calibrated = "CAL" if pred.calibrated else "RAW"
    ear = f"{found.ear:.2f}" if found.ear is not None else "--"
    mar = f"{found.mar:.2f}" if found.mar is not None else "--"
    neck = f"{found.neck_angle:.1f}deg" if (found.neck_angle is not None and found.shoulders_visible) else "NoShld"

    put_text(frame, f"REAL-TIME VISION [{calibrated}]  |  FPS: {fps:.1f}", (22, 36), WHITE)
    put_text(frame, f"Fatigue [{method}]: {pred.fatigue_label} ({pred.fatigue_prob:.2f})", (22, 68), fatigue_color)
    put_text(frame, f"Posture [{pred.posture_detail}]: {pred.posture_label} ({pred.posture_prob:.2f})",
             (22, 98), posture_color, 0.54)
    put_text(frame, f"EAR: {ear}  |  MAR: {mar}  |  Neck: {neck}", (22, 132), (190, 200, 215), 0.48, 1)
    put_text(frame, "[C] Calibrate  [R] Reset  [L] Overlay  [Q] Quit", (22, 162), GREY, 0.45, 1)
    if message:
        put_text(frame, message, (width - 220, 38), (80, 230, 180), 0.65)

    alerts = []  # texts for the red bar
    if pred.fatigue_alert:
        alerts.append("FATIGUE DETECTED")
    if pred.posture_alert:
        alerts.append(f"CORRECT POSTURE ({pred.posture_detail})")
    if alerts:
        cv2.rectangle(frame, (0, height - 42), (width, height), (35, 45, 210), -1)
        put_text(frame, "  !  ".join(alerts), (20, height - 14), (255, 255, 255), 0.68)
    return frame


def run_image_demo(path, extractor, predictor, cfg, show_gui):
    """Show the result for one image or for every image in a folder."""
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    else:
        files = [path]
    if not files:
        print(f"[WARN] No images found at {path}")
        return

    for image_path in files:
        frame = cv2.imread(str(image_path))
        if frame is None:
            continue
        start = time.perf_counter()  # time before processing, for FPS
        found, annotated = extractor.process_frame(frame, draw_landmarks=True)
        pred = predictor.predict(found, frame_bgr=frame)
        fps = 1.0 / max(time.perf_counter() - start, 1e-6)

        print(f"[{image_path.name}] Fatigue={pred.fatigue_label} ({pred.fatigue_prob:.2f}) | "
              f"Posture={pred.posture_label} [{pred.posture_detail}] ({pred.posture_prob:.2f}) | FPS={fps:.1f}")
        if show_gui:
            annotated = draw_boxes(annotated, found, pred, predictor.calibration, cfg)
            cv2.imshow("Demo - test image", draw_panel(annotated, found, pred, fps))
            if cv2.waitKey(0) & 0xFF == ord("q"):
                break
    if show_gui:
        cv2.destroyAllWindows()


def run_video_demo(source, extractor, predictor, cfg, show_gui):
    """Live camera ('webcam') or a video file, frame by frame."""
    video = cv2.VideoCapture(0 if source == "webcam" else source)  # camera 0 or a video file
    if not video.isOpened():
        print(f"[ERROR] Unable to open video source: {source}")
        return

    show_landmarks = True  # draw MediaPipe points and boxes
    last_time = time.perf_counter()  # time of the previous frame
    fps = 0.0                       # smoothed frames per second
    recent = deque(maxlen=10)       # last 10 MediaPipe results, used for calibration
    message = ""                    # short message after [C] / [R]
    message_until = 0.0             # time when the message disappears

    print("[INFO] Live Demo started. Sit normally and press [C] to calibrate, [Q] to quit.")
    while True:
        ok, frame = video.read()
        if not ok:
            break

        found, annotated = extractor.process_frame(frame, draw_landmarks=show_landmarks)
        recent.append(found)
        pred = predictor.predict(found, frame_bgr=frame)

        now = time.perf_counter()
        current_fps = 1.0 / max(now - last_time, 1e-6)
        last_time = now
        fps = current_fps if fps == 0 else 0.85 * fps + 0.15 * current_fps  # smooth the FPS so it does not jump

        if not show_gui:
            continue
        if show_landmarks:
            annotated = draw_boxes(annotated, found, pred, predictor.calibration, cfg)
        shown_message = message if now < message_until else ""
        cv2.imshow("Live Demo - Fatigue & Posture", draw_panel(annotated, found, pred, fps, shown_message))

        key = cv2.waitKey(1) & 0xFF  # pressed key (255 = none)
        if key == ord("q"):
            break
        if key == ord("l"):
            show_landmarks = not show_landmarks
        elif key == ord("c") and predictor.calibrate(list(recent)):
            message, message_until = "CALIBRATED!", time.perf_counter() + 2.0
            print("[INFO] Calibrated: normal sitting position saved.")
        elif key == ord("r"):
            predictor.reset_calibration()
            message, message_until = "CAL RESET", time.perf_counter() + 2.0
            print("[INFO] Calibration reset.")

    video.release()
    if show_gui:
        cv2.destroyAllWindows()


def main():
    """Read the command-line options and start the demo on a camera, video or images."""
    parser = argparse.ArgumentParser(description="Real-time fatigue & posture demo.")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--source", type=str, default="webcam", help="'webcam', a video file, an image or a folder")
    parser.add_argument("--fatigue-model", choices=["mlp", "cnn", "cnn_lstm", "threshold"], default="mlp",
                        help="mlp = MLP on face features, cnn = CNN on eye crops, cnn_lstm = CNN + LSTM, threshold = EAR/MAR rule")
    parser.add_argument("--no-gui", action="store_true", help="Only print results, no window")
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg["paths"]["checkpoints_dir"] = str(resolve_path(cfg["paths"]["checkpoints_dir"]))

    # Images and folders are handled one picture at a time, everything else as a video
    source_path = Path(args.source)
    is_images = args.source != "webcam" and source_path.exists() and (
        source_path.is_dir() or source_path.suffix.lower() in IMAGE_EXTS)

    extractor = LandmarkExtractor(static_image_mode=is_images)  # MediaPipe
    predictor = Predictor(cfg, fatigue_method=args.fatigue_model)  # makes the fatigue / posture decisions
    print(f"[INFO] Fatigue method: {args.fatigue_model} | trained model loaded: {predictor.fatigue_model.loaded}")

    try:
        if is_images:
            run_image_demo(source_path, extractor, predictor, cfg, show_gui=not args.no_gui)
        else:
            run_video_demo(args.source, extractor, predictor, cfg, show_gui=not args.no_gui)
    finally:
        extractor.close()


if __name__ == "__main__":
    main()
