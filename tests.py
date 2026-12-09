"""Quick checks of the code: python -m unittest tests"""

from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from src.config import load_config, resolve_path
from src.data import (FrameSequenceDataset, collect_labeled_images, get_image_transforms,
                      label_from_dirname, split_by_subject, subject_id)
from src.demo import Predictor
from src.features import FrameResult, compute_ear, compute_fatigue_features, compute_mar, compute_posture_features
from src.models import build_model
from src.train import compute_classification_metrics


def write_images(root, cls, names):
    """Create small grey test images root/cls/<name>."""
    d = root / cls
    d.mkdir(parents=True, exist_ok=True)
    for n in names:
        Image.fromarray(np.full((32, 32, 3), 128, dtype=np.uint8)).save(d / n)


class TestLabelsAndSplits(unittest.TestCase):
    """Class labels from folder names and splitting the images by person."""
    def test_label_from_dirname(self):
        """Folder names map to the right class (0 = normal, 1 = alert)."""
        self.assertEqual(label_from_dirname("Closed_Eyes"), 1)
        self.assertEqual(label_from_dirname("Open_Eyes"), 0)
        self.assertEqual(label_from_dirname("Drowsy"), 1)
        self.assertEqual(label_from_dirname("Non Drowsy"), 0)
        self.assertEqual(label_from_dirname("yawn"), 1)
        self.assertEqual(label_from_dirname("no_yawn"), 0)
        self.assertIsNone(label_from_dirname("train"))

    def test_subject_ids(self):
        """Person id is read from MRL and DDD file names."""
        self.assertEqual(subject_id(Path("s0012_00034_0_0_1_0_0_01.png")), "s0012")
        self.assertEqual(subject_id(Path("ZB0042.png")), "zb")
        self.assertEqual(subject_id(Path("zb0042.png")), "zb")

    def test_subject_split_has_no_overlap(self):
        """No person is in two parts of the split at once."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for s in range(6):
                write_images(root / "train", "Closed_Eyes", [f"s{s:04d}_{i:05d}_x.png" for i in range(5)])
                write_images(root / "test", "Open_Eyes", [f"s{s:04d}_{i + 50:05d}_x.png" for i in range(5)])
            items = collect_labeled_images(root)
            self.assertEqual(len(items), 60)
            splits, mode = split_by_subject(items, val_ratio=0.2, test_ratio=0.2, seed=0)
            self.assertTrue(mode.startswith("by_subject"))
            subj = {k: {subject_id(p) for p, _ in v} for k, v in splits.items()}
            self.assertFalse(subj["train"] & subj["test"])
            self.assertFalse(subj["train"] & subj["val"])
            self.assertFalse(subj["val"] & subj["test"])

    def test_sequences_are_consecutive_frames_of_one_recording(self):
        """A sequence = consecutive frames of one recording with one label."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_images(root, "Drowsy", [f"A{i:04d}.png" for i in range(12)])
            write_images(root, "Non Drowsy", [f"a{i:04d}.png" for i in range(12)])
            ds = FrameSequenceDataset(
                collect_labeled_images(root), get_image_transforms(32, False), seq_len=4, stride=4
            )
            self.assertEqual(len(ds), 6)
            for paths, label in ds.windows:
                stems = [p.stem for p in paths]
                self.assertEqual(len({s[0] for s in stems}), 1)  # one recording
                nums = [int(s[1:]) for s in stems]
                self.assertEqual(nums, list(range(nums[0], nums[0] + 4)))
                self.assertEqual(label, 1 if stems[0][0] == "A" else 0)
            x, _ = ds[0]
            self.assertEqual(tuple(x.shape), (4, 3, 32, 32))


class TestGeometryFeatures(unittest.TestCase):
    """EAR, MAR and the size of the feature vectors."""
    def test_ear_open_vs_closed(self):
        # Open eye: vertical distance = 0.4, horizontal = 1.0 -> EAR = 0.4
        """Closed eye has a much smaller EAR than an open eye."""
        open_eye = np.array([
            [0.0, 0.5],
            [0.3, 0.7],
            [0.7, 0.7],
            [1.0, 0.5],
            [0.7, 0.3],
            [0.3, 0.3],
        ])
        closed_eye = np.array([
            [0.0, 0.5],
            [0.3, 0.52],
            [0.7, 0.52],
            [1.0, 0.5],
            [0.7, 0.48],
            [0.3, 0.48],
        ])
        self.assertGreater(compute_ear(open_eye), 0.35)
        self.assertLess(compute_ear(closed_eye), 0.10)

    def test_mar_closed_vs_yawn(self):
        """Open mouth (yawn) has a much bigger MAR than a closed mouth."""
        closed_mouth = np.array([[0.2, 0.5], [0.5, 0.51], [0.8, 0.5], [0.5, 0.49]])
        yawn_mouth = np.array([[0.2, 0.5], [0.5, 0.75], [0.8, 0.5], [0.5, 0.25]])
        self.assertLess(compute_mar(closed_mouth), 0.1)
        self.assertGreater(compute_mar(yawn_mouth), 0.7)

    def test_fatigue_and_posture_vector_dimensions(self):
        """Feature vectors have 12 (face) and 10 (body) numbers and no NaN."""
        eye = np.zeros((6, 3), dtype=np.float32)
        eye[0] = [0.0, 0.5, 0.0]
        eye[3] = [1.0, 0.5, 0.0]
        mouth = np.array([[0.2, 0.7, 0.0], [0.5, 0.65, 0.0], [0.8, 0.7, 0.0], [0.5, 0.75, 0.0]])
        f_vec = compute_fatigue_features(
            left_eye=eye,
            right_eye=eye,
            mouth=mouth,
            nose_tip=[0.5, 0.5, 0.0],
            chin=[0.5, 0.9, 0.0],
            forehead=[0.5, 0.1, 0.0],
            left_cheek=[0.1, 0.5, 0.0],
            right_cheek=[0.9, 0.5, 0.0],
        )
        self.assertEqual(f_vec.shape, (12,))
        self.assertFalse(np.isnan(f_vec).any())

        p_vec = compute_posture_features(
            nose=[0.5, 0.25, 0.0],
            left_ear=[0.42, 0.26, 0.0],
            right_ear=[0.58, 0.26, 0.0],
            left_shoulder=[0.3, 0.5, 0.0],
            right_shoulder=[0.7, 0.5, 0.0],
        )
        self.assertEqual(p_vec.shape, (10,))
        self.assertFalse(np.isnan(p_vec).any())


class TestModelsAndMetrics(unittest.TestCase):
    """Models give the right output shape, metrics are computed."""
    def test_models_output_shape_and_metrics(self):

        """MLP, CNN and CNN + LSTM return (batch, 2); metrics contain F1 and ROC-AUC."""
        cfg = load_config()
        cfg["_runtime"] = {"no_pretrained": True}
        mlp = build_model("mlp", "fatigue", input_dim=12, num_classes=2, cfg=cfg)
        out = mlp(torch.randn(4, 12))
        self.assertEqual(out.shape, (4, 2))
        self.assertEqual(build_model("cnn", "eyes", 0, 2, cfg)(torch.randn(2, 3, 64, 64)).shape, (2, 2))
        self.assertEqual(build_model("cnn_lstm", "fatigue", 0, 2, cfg)(torch.randn(2, 4, 3, 64, 64)).shape, (2, 2))

        probs = torch.softmax(out, dim=1).detach().numpy()
        metrics = compute_classification_metrics(np.array([0, 1, 0, 1]), probs)
        self.assertIn("f1_macro", metrics)
        self.assertIn("roc_auc", metrics)


class TestCalibrationAndMultiAxisPosture(unittest.TestCase):
    """Calibration and the posture alert when leaning towards the screen."""
    def test_calibration_ear_guard_and_3d_box_posture(self):

        """After calibration the normal position is OK and leaning forward gives an alert."""
        cfg = load_config()
        cfg["paths"]["checkpoints_dir"] = str(resolve_path(cfg["paths"]["checkpoints_dir"]))
        predictor = Predictor(cfg)

        # Neutral sample: open eyes (EAR=0.35), mouth closed (MAR=0.02), shoulders cropped
        neutral = FrameResult(
            fatigue_features=np.zeros(12, dtype=np.float32),
            posture_features=np.zeros(10, dtype=np.float32),
            ear=0.35,
            mar=0.02,
            face_box=(0.35, 0.25, 0.65, 0.55),
            face_center_x=0.50,
            face_center_y=0.40,
            face_height=0.30,
            shoulders_visible=False,
            face_detected=True,
            pose_detected=True,
        )
        self.assertTrue(predictor.calibrate([neutral] * 5))
        pred_ok = predictor.predict(neutral)
        self.assertEqual(pred_ok.posture_label, "GOOD")
        self.assertIn(pred_ok.fatigue_label, ("AWAKE", "DROWSY"))

        # Lean forward toward monitor (Z-axis: face_height grows 0.30 -> 0.42 = +40%)
        lean_fwd = FrameResult(
            fatigue_features=np.zeros(12, dtype=np.float32),
            posture_features=np.zeros(10, dtype=np.float32),
            ear=0.34,
            mar=0.02,
            face_box=(0.30, 0.20, 0.70, 0.62),
            face_center_x=0.50,
            face_center_y=0.41,
            face_height=0.42,
            shoulders_visible=False,
            face_detected=True,
            pose_detected=True,
        )
        for _ in range(15):
            pred_fwd = predictor.predict(lean_fwd)
        self.assertTrue(pred_fwd.posture_alert)
        self.assertIn("FWD(Z)", pred_fwd.posture_detail)


if __name__ == "__main__":
    unittest.main()
