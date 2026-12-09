"""MediaPipe points -> geometric features (EAR, MAR, angles), and building the feature CSVs.

    python -m src.features --task fatigue                     # data/raw/fatigue_ddd -> data/processed/fatigue_features.csv
    python -m src.features --task posture --max-images 2000   # data/raw/posture_roboflow -> posture_features.csv

MediaPipe: face = 468 points, body = 33 points. Works with the older ("solutions")
and the newer ("tasks", mediapipe >= 0.10) MediaPipe API.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
import random
import urllib.request

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.config import PROJECT_ROOT, load_config, resolve_path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}  # file types treated as images

# Column names of the feature CSVs (same order as the vectors below)
FATIGUE_FEATURE_COLS = ["ear_left", "ear_right", "ear_avg", "ear_diff", "mar", "face_aspect",
                        "nose_chin_ratio", "forehead_nose_ratio", "yaw_asym", "eye_roll",
                        "mouth_width_ratio", "composite_score"]
POSTURE_FEATURE_COLS = ["shoulder_width", "shoulder_slope_deg", "neck_angle_left", "neck_angle_right",
                        "neck_angle_avg", "head_drop_ratio", "nose_drop_ratio", "horiz_offset",
                        "ear_z_diff", "torso_lean_deg"]

EPS = 1e-6  # tiny number added to divisors so we never divide by zero


def euclidean_distance(p1, p2):
    """Straight-line distance between two points (2D or 3D)."""
    a = np.asarray(p1, dtype=np.float32)
    b = np.asarray(p2, dtype=np.float32)
    return float(np.linalg.norm(a - b))


def compute_ear(eye_pts):
    """Eye Aspect Ratio: eye height / eye width. Open eye ~0.3, closed eye ~0.1.

    eye_pts = 6 points: [outer corner, upper 1, upper 2, inner corner, lower 2, lower 1]
    EAR = (|p1 - p5| + |p2 - p4|) / (2 * |p0 - p3|)
    """
    pts = np.asarray(eye_pts, dtype=np.float32)  # the 6 eye points
    if len(pts) != 6:
        raise ValueError(f"Expected 6 eye landmarks, got {len(pts)}")
    height_1 = euclidean_distance(pts[1], pts[5])  # eye height, outer part
    height_2 = euclidean_distance(pts[2], pts[4])  # eye height, inner part
    width = euclidean_distance(pts[0], pts[3])  # eye width, corner to corner
    return (height_1 + height_2) / (2.0 * width + EPS)


def compute_mar(mouth_pts):
    """Mouth Aspect Ratio: mouth opening / mouth width. Grows a lot when yawning.

    4 points: [left corner, top middle, right corner, bottom middle]
    6 points: same idea as EAR, ring around the mouth
    """
    pts = np.asarray(mouth_pts, dtype=np.float32)
    if len(pts) == 4:
        opening = euclidean_distance(pts[1], pts[3])
        width = euclidean_distance(pts[0], pts[2])
        return opening / (width + EPS)
    if len(pts) == 6:
        opening_1 = euclidean_distance(pts[1], pts[5])
        opening_2 = euclidean_distance(pts[2], pts[4])
        width = euclidean_distance(pts[0], pts[3])
        return (opening_1 + opening_2) / (2.0 * width + EPS)
    raise ValueError(f"Expected 4 or 6 mouth landmarks, got {len(pts)}")


def compute_angle_deg(p_top, p_bottom):
    """Angle between the line p_bottom -> p_top and the vertical, in degrees (0 = straight up)."""
    dx = abs(float(p_top[0]) - float(p_bottom[0]))  # horizontal shift
    dy = abs(float(p_bottom[1]) - float(p_top[1]))  # vertical distance
    return float(np.degrees(np.arctan2(dx, dy + EPS)))


def compute_fatigue_features(left_eye, right_eye, mouth, nose_tip, chin, forehead, left_cheek, right_cheek):
    """12 numbers describing the face, used by the fatigue MLP.

    All distances are divided by the face size, so the result does not depend on how far
    the person sits from the camera. Points are (x, y[, z]) in image coordinates 0..1.

     0 EAR_left          1 EAR_right         2 EAR_avg            3 EAR_diff (asymmetry)
     4 MAR (yawning)     5 face height/width 6 nose-chin / height 7 forehead-nose / height
     8 yaw asymmetry (head turned left/right)  9 eye line tilt (head roll)
    10 mouth width / face width               11 MAR - EAR_avg (simple combined score)
    """
    ear_left = compute_ear(left_eye)
    ear_right = compute_ear(right_eye)
    ear_avg = (ear_left + ear_right) / 2
    ear_diff = abs(ear_left - ear_right)
    mar = compute_mar(mouth)

    face_width = euclidean_distance(left_cheek[:2], right_cheek[:2]) + EPS  # cheek to cheek
    face_height = euclidean_distance(forehead[:2], chin[:2]) + EPS  # forehead to chin
    face_aspect = face_height / face_width

    # Head tilted down/up changes these two proportions
    nose_chin = euclidean_distance(nose_tip[:2], chin[:2]) / face_height
    forehead_nose = euclidean_distance(forehead[:2], nose_tip[:2]) / face_height

    # Head turned sideways: the nose gets closer to one cheek
    to_left_cheek = euclidean_distance(nose_tip[:2], left_cheek[:2])
    to_right_cheek = euclidean_distance(nose_tip[:2], right_cheek[:2])
    yaw_asym = (to_left_cheek - to_right_cheek) / (to_left_cheek + to_right_cheek + EPS)  # 0 = looking straight

    # Head tilted to a shoulder: one eye is higher than the other
    left_eye_center = np.mean(left_eye[:, :2], axis=0)
    right_eye_center = np.mean(right_eye[:, :2], axis=0)
    eye_roll = (right_eye_center[1] - left_eye_center[1]) / (  # 0 = eyes on one level
        euclidean_distance(left_eye_center, right_eye_center) + EPS)

    mouth_width = euclidean_distance(mouth[0][:2], mouth[2][:2]) / face_width
    composite = mar - ear_avg  # grows when the mouth opens and the eyes close

    return np.array([ear_left, ear_right, ear_avg, ear_diff, mar, face_aspect, nose_chin,
                     forehead_nose, yaw_asym, eye_roll, mouth_width, composite], dtype=np.float32)


def compute_posture_features(nose, left_ear, right_ear, left_shoulder, right_shoulder,
                             left_hip=None, right_hip=None):
    """10 numbers describing the sitting posture, used by the posture MLP.

     0 shoulder width          1 shoulder slope (deg)     2 neck angle left (deg)
     3 neck angle right (deg)  4 neck angle average       5 ears height above shoulders / shoulder width
     6 nose height above shoulders / shoulder width       7 nose sideways offset / shoulder width
     8 ears minus shoulders depth (z), > 0 = leaning forward (0 if no z)
     9 torso lean (deg) shoulders -> hips (neck angle if hips are not visible)
    """
    shoulder_l = np.asarray(left_shoulder, dtype=np.float32)
    shoulder_r = np.asarray(right_shoulder, dtype=np.float32)
    ear_l = np.asarray(left_ear, dtype=np.float32)
    ear_r = np.asarray(right_ear, dtype=np.float32)
    nose_pt = np.asarray(nose, dtype=np.float32)

    shoulder_width = euclidean_distance(shoulder_l[:2], shoulder_r[:2]) + EPS  # other distances are divided by it
    shoulders_mid = (shoulder_l + shoulder_r) / 2  # point between the shoulders
    ears_mid = (ear_l + ear_r) / 2  # point between the ears

    shoulder_dy = abs(shoulder_l[1] - shoulder_r[1])
    shoulder_dx = abs(shoulder_l[0] - shoulder_r[0])
    shoulder_slope = float(np.degrees(np.arctan2(shoulder_dy, shoulder_dx + EPS)))  # 0 = shoulders level

    # Ear above shoulder = upright; ear in front of shoulder = head pushed forward ("text neck")
    neck_left = compute_angle_deg(ear_l[:2], shoulder_l[:2])
    neck_right = compute_angle_deg(ear_r[:2], shoulder_r[:2])
    neck_avg = (neck_left + neck_right) / 2

    # Image y grows downwards, so "shoulder y - head y" = how high the head is above the shoulders
    head_drop_ratio = float((shoulders_mid[1] - ears_mid[1]) / shoulder_width)
    nose_drop_ratio = float((shoulders_mid[1] - nose_pt[1]) / shoulder_width)
    horiz_offset = float((nose_pt[0] - shoulders_mid[0]) / shoulder_width)

    if len(ears_mid) > 2 and len(shoulders_mid) > 2:
        ear_z_diff = float(ears_mid[2] - shoulders_mid[2])  # depth: head in front of the shoulders
    else:
        ear_z_diff = 0.0

    if left_hip is not None and right_hip is not None:
        hips_mid = (np.asarray(left_hip, dtype=np.float32) + np.asarray(right_hip, dtype=np.float32)) / 2
        torso_lean = compute_angle_deg(shoulders_mid[:2], hips_mid[:2])  # tilt of the back
    else:
        torso_lean = neck_avg

    return np.array([shoulder_width, shoulder_slope, neck_left, neck_right, neck_avg, head_drop_ratio,
                     nose_drop_ratio, horiz_offset, ear_z_diff, torso_lean], dtype=np.float32)


# Numbers of face landmarks in MediaPipe Face Mesh (same in both APIs)
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]     # 6 points for EAR
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]
MOUTH_IDX = [61, 13, 291, 14]                     # left corner, top, right corner, bottom (for MAR)
NOSE_TIP_IDX = 1
CHIN_IDX = 152
FOREHEAD_IDX = 10
LEFT_CHEEK_IDX = 234
RIGHT_CHEEK_IDX = 454

# Numbers of body landmarks in MediaPipe Pose
NOSE, LEFT_EAR, RIGHT_EAR = 0, 7, 8
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_HIP, RIGHT_HIP = 23, 24

# Model files for the "tasks" API, downloaded once into checkpoints/mediapipe/
FACE_TASK_URL = ("https://storage.googleapis.com/mediapipe-models/"
                 "face_landmarker/face_landmarker/float16/1/face_landmarker.task")
POSE_TASK_URL = ("https://storage.googleapis.com/mediapipe-models/"
                 "pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task")


@dataclass
class FrameResult:
    """Everything found in one frame. Positions are in image coordinates 0..1."""
    fatigue_features: object = None   # 12 numbers (np.array) or None if no face
    posture_features: object = None   # 10 numbers (np.array) or None if no body
    ear: float = None                 # average eye openness
    mar: float = None                 # mouth openness
    neck_angle: float = None          # average neck angle (deg)
    face_box: tuple = None            # (x_min, y_min, x_max, y_max) of the face
    face_center_x: float = None
    face_center_y: float = None
    face_height: float = None         # bigger = closer to the camera
    eye_boxes: list = None            # boxes of both eyes, for the eye CNN
    shoulders_visible: bool = False   # both shoulders clearly in the picture
    face_detected: bool = False
    pose_detected: bool = False


def eye_box(eye_points, padding=0.6):
    """Square box around one eye, a bit bigger than the eye (similar to MRL eye crops)."""
    center_x = float(np.mean(eye_points[:, 0]))  # eye center
    center_y = float(np.mean(eye_points[:, 1]))
    eye_width = float(np.max(eye_points[:, 0]) - np.min(eye_points[:, 0]))
    half = eye_width * (1.0 + padding) / 2  # half of the box side
    box = [center_x - half, center_y - half, center_x + half, center_y + half]
    return tuple(float(np.clip(v, 0.0, 1.0)) for v in box)


def download_task_model(filename, url):
    """Path to a MediaPipe .task file; downloads it the first time."""
    folder = PROJECT_ROOT / "checkpoints" / "mediapipe"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / filename
    if not path.exists():
        urllib.request.urlretrieve(url, str(path))
    return path


def fill_face_result(coords, result):
    """Compute fatigue features and face position from the 468 face points."""
    features = compute_fatigue_features(
        left_eye=coords[LEFT_EYE_IDX], right_eye=coords[RIGHT_EYE_IDX], mouth=coords[MOUTH_IDX],
        nose_tip=coords[NOSE_TIP_IDX], chin=coords[CHIN_IDX], forehead=coords[FOREHEAD_IDX],
        left_cheek=coords[LEFT_CHEEK_IDX], right_cheek=coords[RIGHT_CHEEK_IDX])
    result.fatigue_features = features
    result.ear = float(features[2])
    result.mar = float(features[4])

    x_min, x_max = np.clip([coords[:, 0].min(), coords[:, 0].max()], 0.0, 1.0)  # face box from the extreme points
    y_min, y_max = np.clip([coords[:, 1].min(), coords[:, 1].max()], 0.0, 1.0)
    result.face_box = (float(x_min), float(y_min), float(x_max), float(y_max))
    result.face_center_x = float(x_min + x_max) / 2
    result.face_center_y = float(y_min + y_max) / 2
    result.face_height = max(1e-4, float(y_max - y_min))
    result.eye_boxes = [eye_box(coords[LEFT_EYE_IDX]), eye_box(coords[RIGHT_EYE_IDX])]
    result.face_detected = True


def fill_pose_result(coords, visibility, result):
    """Compute posture features from the 33 body points (visibility = how sure MediaPipe is, 0..1)."""
    # Shoulders count as visible only if MediaPipe is sure and they are not at the bottom edge
    shoulders_ok = (visibility[LEFT_SHOULDER] >= 0.5 and visibility[RIGHT_SHOULDER] >= 0.5
                    and 0.0 <= coords[LEFT_SHOULDER][1] <= 0.98
                    and 0.0 <= coords[RIGHT_SHOULDER][1] <= 0.98)
    hips_ok = visibility[LEFT_HIP] > 0.4 and visibility[RIGHT_HIP] > 0.4  # hips in the picture (often not, when sitting)

    features = compute_posture_features(
        nose=coords[NOSE], left_ear=coords[LEFT_EAR], right_ear=coords[RIGHT_EAR],
        left_shoulder=coords[LEFT_SHOULDER], right_shoulder=coords[RIGHT_SHOULDER],
        left_hip=coords[LEFT_HIP] if hips_ok else None,
        right_hip=coords[RIGHT_HIP] if hips_ok else None)
    result.posture_features = features
    result.neck_angle = float(features[4])
    result.shoulders_visible = bool(shoulders_ok)
    result.pose_detected = True


def points_to_array(landmarks):
    """MediaPipe landmark list -> numpy array (points, 3) with x, y, z."""
    return np.array([[p.x, p.y, p.z] for p in landmarks], dtype=np.float32)


class LandmarkExtractor:
    """Runs MediaPipe on a frame and returns an FrameResult. available=False if MediaPipe is missing."""

    def __init__(self, static_image_mode=False, min_detection_confidence=0.5,
                 min_tracking_confidence=0.5, enable_face=True, enable_pose=True):
        """Load the MediaPipe face and / or body model. Sets available=False if it fails."""
        self.available = False  # True when MediaPipe has loaded
        self.api = None         # "solutions" (older MediaPipe) or "tasks" (newer)
        self.face_model = None  # MediaPipe face model (None = off)
        self.pose_model = None  # MediaPipe body model (None = off)
        try:
            import mediapipe as mp
            self.mp = mp
            if hasattr(mp, "solutions"):
                self.load_solutions(static_image_mode, min_detection_confidence,
                                    min_tracking_confidence, enable_face, enable_pose)
            elif hasattr(mp, "tasks"):
                self.load_tasks(min_detection_confidence, min_tracking_confidence, enable_face, enable_pose)
            self.available = self.api is not None
        except Exception:
            self.available = False

    def load_solutions(self, static_image_mode, min_detection, min_tracking, enable_face, enable_pose):
        """Set up the older MediaPipe API (mp.solutions)."""
        solutions = self.mp.solutions
        self.api = "solutions"
        self.drawing = solutions.drawing_utils
        if enable_face:
            self.face_model = solutions.face_mesh.FaceMesh(
                static_image_mode=static_image_mode, max_num_faces=1, refine_landmarks=True,
                min_detection_confidence=min_detection, min_tracking_confidence=min_tracking)
        if enable_pose:
            self.pose_model = solutions.pose.Pose(
                static_image_mode=static_image_mode, model_complexity=0,
                min_detection_confidence=min_detection, min_tracking_confidence=min_tracking)

    def load_tasks(self, min_detection, min_tracking, enable_face, enable_pose):
        """Set up the newer MediaPipe API (mp.tasks), downloading the model files if needed."""
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self.api = "tasks"
        self.vision = vision
        if enable_face:
            options = vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(
                    model_asset_path=str(download_task_model("face_landmarker.task", FACE_TASK_URL))),
                running_mode=vision.RunningMode.IMAGE, num_faces=1,
                min_face_detection_confidence=min_detection, min_tracking_confidence=min_tracking)
            self.face_model = vision.FaceLandmarker.create_from_options(options)
        if enable_pose:
            options = vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(
                    model_asset_path=str(download_task_model("pose_landmarker_lite.task", POSE_TASK_URL))),
                running_mode=vision.RunningMode.IMAGE, num_poses=1,
                min_pose_detection_confidence=min_detection, min_tracking_confidence=min_tracking)
            self.pose_model = vision.PoseLandmarker.create_from_options(options)

    def close(self):
        """Free the MediaPipe models."""
        if self.face_model is not None:
            self.face_model.close()
        if self.pose_model is not None:
            self.pose_model.close()

    def process_frame(self, frame_bgr, draw_landmarks=False):
        """Find face and body in a BGR frame (OpenCV format). Returns (result, frame with drawings)."""
        result = FrameResult()  # filled below with what was found
        annotated = frame_bgr.copy() if draw_landmarks else frame_bgr  # frame with drawings
        if not self.available:
            return result, annotated

        import cv2
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)  # MediaPipe expects RGB
        if self.api == "tasks":
            self.process_with_tasks(frame_rgb, result, annotated, draw_landmarks)
        else:
            self.process_with_solutions(frame_rgb, result, annotated, draw_landmarks)
        return result, annotated

    def process_with_tasks(self, frame_rgb, result, annotated, draw):
        """Detection with the newer MediaPipe API."""
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=frame_rgb)  # frame in MediaPipe format
        drawing = self.vision.drawing_utils

        if self.face_model is not None:
            faces = self.face_model.detect(image).face_landmarks  # found faces (max 1)
            if faces:
                fill_face_result(points_to_array(faces[0]), result)
                if draw:
                    drawing.draw_landmarks(
                        image=annotated, landmark_list=faces[0],
                        connections=self.vision.FaceLandmarksConnections.FACE_LANDMARKS_CONTOURS,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=drawing.DrawingSpec(color=(0, 200, 120), thickness=1,
                                                                    circle_radius=1))

        if self.pose_model is not None:
            poses = self.pose_model.detect(image).pose_landmarks
            if poses:
                points = poses[0]
                visibility = np.array([getattr(p, "visibility", 1.0) or 1.0 for p in points], dtype=np.float32)  # how sure MediaPipe is about each point
                fill_pose_result(points_to_array(points), visibility, result)
                if draw:
                    drawing.draw_landmarks(image=annotated, landmark_list=points,
                                           connections=self.vision.PoseLandmarksConnections.POSE_LANDMARKS)

    def process_with_solutions(self, frame_rgb, result, annotated, draw):
        """Detection with the older MediaPipe API."""
        solutions = self.mp.solutions
        frame_rgb.flags.writeable = False  # lets MediaPipe skip a copy of the frame

        if self.face_model is not None:
            faces = self.face_model.process(frame_rgb).multi_face_landmarks
            if faces:
                fill_face_result(points_to_array(faces[0].landmark), result)
                if draw:
                    self.drawing.draw_landmarks(
                        image=annotated, landmark_list=faces[0],
                        connections=solutions.face_mesh.FACEMESH_CONTOURS, landmark_drawing_spec=None,
                        connection_drawing_spec=self.drawing.DrawingSpec(color=(0, 200, 120), thickness=1,
                                                                         circle_radius=1))

        if self.pose_model is not None:
            pose = self.pose_model.process(frame_rgb).pose_landmarks
            if pose:
                visibility = np.array([p.visibility for p in pose.landmark], dtype=np.float32)
                fill_pose_result(points_to_array(pose.landmark), visibility, result)
                if draw:
                    self.drawing.draw_landmarks(image=annotated, landmark_list=pose,
                                                connections=solutions.pose.POSE_CONNECTIONS)


# Words in a folder / class name -> label (0 = normal, 1 = alert)
FATIGUE_CLASSES = {"non drowsy": 0, "awake": 0, "normal": 0, "drowsy": 1, "fatigue": 1}
POSTURE_CLASSES = {"good": 0, "normal": 0, "correct": 0, "upright": 0, "proper": 0,
                   "bad": 1, "slouch": 1, "incorrect": 1, "hunch": 1, "lean": 1, "poor": 1}


def match_label(name, class_map):
    """Label for a class / folder name, or None if no word from class_map is in it."""
    name = name.lower().replace("_", " ").replace("-", " ")  # same form for "Non_Drowsy" and "non drowsy"
    for word, label in class_map.items():
        if word in name:
            return label
    return None


def split_from_path(path):
    """'train' / 'val' / 'test' from the folder names in the path (default: train)."""
    folders = [part.lower() for part in path.parts]
    if "test" in folders:
        return "test"
    if "valid" in folders or "val" in folders:
        return "val"
    return "train"


def read_yolo_class_names(root_dir):
    """{class number: class name} from the data.yaml of a Roboflow YOLO export."""
    import yaml

    yaml_files = list(root_dir.rglob("data.yaml"))
    if not yaml_files:
        return {}
    names = yaml.safe_load(yaml_files[0].read_text(encoding="utf-8")).get("names", [])
    if isinstance(names, dict):
        return {int(number): str(name) for number, name in names.items()}
    return {number: str(name) for number, name in enumerate(names)}


def first_yolo_class(label_file):
    """Class number of the first box in a YOLO label file, or None if the file is empty."""
    for line in label_file.read_text(encoding="utf-8").splitlines():
        if line.strip():
            return int(line.split()[0])
    return None


def collect_yolo_images(root_dir, class_map):
    """Images of a Roboflow YOLO export (images/ + labels/ folders) as (path, label, split)."""
    class_names = read_yolo_class_names(root_dir)
    if not class_names:
        return []

    items = []
    for image_path in root_dir.rglob("*"):
        if image_path.suffix.lower() not in IMAGE_EXTS or image_path.parent.name.lower() != "images":
            continue
        label_file = image_path.parent.parent / "labels" / f"{image_path.stem}.txt"  # YOLO label file of this image
        if not label_file.exists():
            continue
        class_number = first_yolo_class(label_file)
        label = match_label(class_names.get(class_number, ""), class_map)
        if label is not None:
            items.append((image_path, label, split_from_path(image_path)))
    return items


def collect_feature_images(root_dir, class_map):
    """All images as (path, label, split). Label from the folder name, or from YOLO labels."""
    if not root_dir.exists():
        return []
    items = []
    for path in root_dir.rglob("*"):
        if path.suffix.lower() not in IMAGE_EXTS:
            continue
        label = match_label(path.parent.name, class_map)
        if label is not None:
            items.append((path, label, split_from_path(path)))

    if not items:  # folders are not named after classes -> maybe a YOLO export
        items = collect_yolo_images(root_dir, class_map)
    return items


def balanced_sample(samples, max_images):
    """At most max_images samples with (about) the same number for every class."""
    rng = random.Random(42)  # fixed seed = the same sample every time
    by_class = {}  # label -> list of samples
    for sample in samples:
        by_class.setdefault(sample[1], []).append(sample)

    per_class = max(1, max_images // len(by_class))  # images per class
    chosen = []
    for class_samples in by_class.values():
        rng.shuffle(class_samples)
        chosen.extend(class_samples[:per_class])
    rng.shuffle(chosen)
    return chosen[:max_images]


def run_extraction(task, input_dir, output_csv, max_images=None):
    """Extract features from all images of input_dir and write them to output_csv."""
    if task == "fatigue":
        class_map, columns = FATIGUE_CLASSES, FATIGUE_FEATURE_COLS
    elif task == "posture":
        class_map, columns = POSTURE_CLASSES, POSTURE_FEATURE_COLS
    else:
        raise ValueError(f"Unsupported task: {task}")

    samples = collect_feature_images(input_dir, class_map)  # (path, label, split) of every image
    if not samples:
        print(f"[WARN] No labeled images found in {input_dir}")
        return
    if max_images is not None and len(samples) > max_images:
        samples = balanced_sample(samples, max_images)

    # Face model for fatigue, body model for posture
    extractor = LandmarkExtractor(static_image_mode=True,
                                  enable_face=(task == "fatigue"), enable_pose=(task == "posture"))
    if not extractor.available:
        print("[ERROR] MediaPipe is not installed or unavailable in this environment.")
        return

    rows = []     # one dict per image = one row of the CSV
    skipped = 0   # images that could not be read or where nothing was detected
    for image_path, label, split in tqdm(samples, desc=f"Extracting {task} features"):
        image = cv2.imread(str(image_path))
        if image is None:
            skipped += 1
            continue
        result, _ = extractor.process_frame(image)
        features = result.fatigue_features if task == "fatigue" else result.posture_features
        if features is None:
            skipped += 1
            continue
        row = dict(zip(columns, [float(v) for v in features]))  # one row of the CSV
        row["label"] = label
        row["split"] = split
        row["source_file"] = image_path.name
        rows.append(row)
    extractor.close()

    if not rows:
        print(f"[WARN] No landmarks extracted (skipped={skipped}).")
        return
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_csv, index=False)
    print(f"[OK] Saved {len(rows)} feature vectors to {output_csv} (skipped {skipped} frames without detections).")


def main():
    """Read the command-line options and build the feature CSV."""
    parser = argparse.ArgumentParser(description="Extract MediaPipe features from raw image folders.")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--task", choices=["fatigue", "posture"], required=True)
    parser.add_argument("--input-dir", type=str, default=None)
    parser.add_argument("--max-images", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw_dir = resolve_path(cfg["paths"]["raw_data_dir"])
    default_dir = raw_dir / ("fatigue_ddd" if args.task == "fatigue" else "posture_roboflow")  # where the images are by default
    input_dir = Path(args.input_dir) if args.input_dir else default_dir
    output_csv = resolve_path(cfg["paths"]["processed_data_dir"]) / f"{args.task}_features.csv"  # result file
    run_extraction(args.task, input_dir, output_csv, max_images=args.max_images)


if __name__ == "__main__":
    main()
