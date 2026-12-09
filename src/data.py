"""Datasets and DataLoaders.

MLP:        data/processed/<task>_features.csv (MediaPipe features)
CNN:        single images, class = folder name (e.g. Closed_Eyes / Open_Eyes)
CNN + LSTM: sequences of consecutive frames of one recording (DDD: Drowsy / Non Drowsy)
Image data is split by person, so the same person is never in train and val/test at once.
"""

import os
from pathlib import Path
import random

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import DataLoader, Dataset

from src.features import FATIGUE_FEATURE_COLS, IMAGE_EXTS, POSTURE_FEATURE_COLS

class TabularFeatureDataset(Dataset):
    """One sample = feature vector of one frame + its label."""

    def __init__(self, features, labels):
        """Store all features and labels as tensors."""
        self.X = torch.tensor(features, dtype=torch.float32)  # (samples, features)
        self.y = torch.tensor(labels, dtype=torch.long)        # (samples,)

    def __len__(self):
        """Number of samples."""
        return len(self.y)

    def __getitem__(self, index):
        """One sample: (feature vector, label)."""
        return self.X[index], self.y[index]


def split_dataframe(df, val_split, seed):
    """Split the table into train / val / test. Uses the 'split' column if the CSV already has one."""
    splits_in_file = set(df["split"].unique()) if "split" in df.columns else set()

    if "train" in splits_in_file and "val" in splits_in_file:
        train_df = df[df["split"] == "train"]
        val_df = df[df["split"] == "val"]
        test_df = df[df["split"] == "test"] if "test" in splits_in_file else val_df
        return train_df, val_df, test_df

    # No ready split: 15% test, then val_split of the rest for validation (same class ratio everywhere)
    train_val_df, test_df = train_test_split(df, test_size=0.15, stratify=df["label"], random_state=seed)
    train_df, val_df = train_test_split(train_val_df, test_size=val_split,
                                        stratify=train_val_df["label"], random_state=seed)
    return train_df, val_df, test_df


def load_feature_dataloaders(csv_path, task, batch_size=32, val_split=0.2, seed=42):
    """Read the feature CSV and return (loaders, scaler, number_of_features)."""
    df = pd.read_csv(csv_path)
    columns = FATIGUE_FEATURE_COLS if task == "fatigue" else POSTURE_FEATURE_COLS  # feature columns = model input
    train_df, val_df, test_df = split_dataframe(df, val_split, seed)

    # The scaler learns mean / std on train only, so val and test stay unseen
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[columns].values)  # normalized features (mean 0, std 1)
    X_val = scaler.transform(val_df[columns].values)
    X_test = scaler.transform(test_df[columns].values)

    loaders = {  # DataLoaders for train / val / test
        "train": DataLoader(TabularFeatureDataset(X_train, train_df["label"].values),
                            batch_size=batch_size, shuffle=True),
        "val": DataLoader(TabularFeatureDataset(X_val, val_df["label"].values), batch_size=batch_size),
        "test": DataLoader(TabularFeatureDataset(X_test, test_df["label"].values), batch_size=batch_size),
    }
    return loaders, scaler, len(columns)


# Folder name -> label. 1 = alert class (eyes closed / drowsy / yawning), 0 = normal.
# Words for 0 are checked first: "Non Drowsy" contains "drowsy", "no_yawn" contains "yawn".
NEGATIVE_WORDS = ["non", "not", "no_", "no ", "no-", "open", "awake", "alert", "normal"]
POSITIVE_WORDS = ["closed", "close", "drowsy", "sleep", "yawn"]


def label_from_dirname(name):
    """0 / 1 from a folder name, or None if the folder is not a class folder (e.g. 'train')."""
    name = name.lower().strip()
    for word in NEGATIVE_WORDS:
        if word in name:
            return 0
    for word in POSITIVE_WORDS:
        if word in name:
            return 1
    if name in ("no", "0"):
        return 0
    if name == "1":
        return 1
    return None


def folder_label(image_path, data_dir):
    """Label of an image = label of the nearest parent folder with a class name."""
    for folder in image_path.relative_to(data_dir).parents:
        if folder.name:
            label = label_from_dirname(folder.name)
            if label is not None:
                return label
    return None


def collect_labeled_images(data_dir):
    """List of (image_path, label) for all images below data_dir."""
    data_dir = Path(data_dir)
    items = []  # (image path, label) pairs
    # followlinks=True: class folders may be links (the Colab notebook links the eye folders)
    for folder, _, file_names in os.walk(data_dir, followlinks=True):
        for file_name in file_names:
            path = Path(folder) / file_name
            if path.suffix.lower() not in IMAGE_EXTS:
                continue
            label = folder_label(path, data_dir)
            if label is not None:
                items.append((path, label))

    if not items:
        raise FileNotFoundError(
            f"No labelled images found under {data_dir}. Expected class folders such as "
            "'Closed_Eyes'/'Open_Eyes' or 'Drowsy'/'Non Drowsy'.")
    items.sort()
    return items


def leading_letters(text):
    """Letters at the start of a text: 'ZB0042' -> 'ZB'."""
    letters = ""
    for char in text:
        if not char.isalpha():
            break
        letters += char
    return letters


def subject_id(path):
    """Which person is in the image, or None if the file name does not tell.

    MRL Eye:  s0012_00034_0_0_1_0_0_01.png -> 's0012'
    DDD:      A0123.png / a0123.png        -> 'a'  (letters = person; upper / lower case is
                                              the same person in the drowsy / non-drowsy folder)
    """
    name = path.name
    first_part = name.split("_")[0]
    if "_" in name and first_part[:1] in ("s", "S") and first_part[1:].isdigit():
        return first_part.lower()

    letters = leading_letters(path.stem)
    rest = path.stem[len(letters):]
    if letters and rest[:1].isdigit():
        return letters.lower()
    return None


def recording_id(path):
    """(recording, frame number) of a DDD frame: 'Drowsy/A0123.png' -> ('Drowsy/A', 123)."""
    letters = leading_letters(path.stem)
    number = path.stem[len(letters):]
    if letters and number.isdigit():
        return f"{path.parent.name}/{letters}", int(number)
    return f"{path.parent.name}/{path.stem}", 0


def random_split(items, val_ratio, test_ratio, seed):
    """Split single images at random (used only when there are no person ids)."""
    shuffled = list(items)  # copy, so the original order stays
    random.Random(seed).shuffle(shuffled)
    n_test = int(len(shuffled) * test_ratio)  # number of test images
    n_val = int(len(shuffled) * val_ratio)  # number of validation images
    return {
        "test": shuffled[:n_test],
        "val": shuffled[n_test:n_test + n_val],
        "train": shuffled[n_test + n_val:],
    }


def split_by_subject(items, val_ratio, test_ratio, seed):
    """Split so that every person is only in train, only in val or only in test.

    Returns (splits, description). splits = {"train": [...], "val": [...], "test": [...]}.
    """
    images_of_person = {}  # person id -> list of (path, label)
    unknown = 0            # images without a person id
    for path, label in items:
        person = subject_id(path)
        if person is None:
            unknown += 1
            person = "__image_" + path.name  # every unknown image is its own "person"
        images_of_person.setdefault(person, []).append((path, label))

    known_people = [p for p in images_of_person if not p.startswith("__image_")]  # people with a real id from the file name
    if len(known_people) < 3 or unknown > len(items) / 2:
        splits = random_split(items, val_ratio, test_ratio, seed)
        return splits, "random_per_image (no subject ids found)"

    people = sorted(images_of_person)  # all person ids, shuffled below
    random.Random(seed).shuffle(people)

    # Fill test first, then val, the remaining people go to train
    splits = {"train": [], "val": [], "test": []}
    for person in people:
        if len(splits["test"]) < test_ratio * len(items):
            target = "test"
        elif len(splits["val"]) < val_ratio * len(items):
            target = "val"
        else:
            target = "train"
        splits[target].extend(images_of_person[person])
    return splits, f"by_subject ({len(known_people)} subjects)"


def load_rgb(path):
    """Open an image as RGB (grey MRL eye images get 3 identical channels)."""
    with Image.open(path) as image:
        return image.convert("RGB")


class ImageClassificationDataset(Dataset):
    """One sample = one image (3, H, W) + label."""

    def __init__(self, items, transform):
        """items = list of (image path, label)."""
        self.items = list(items)    # list of (path, label)
        self.transform = transform  # resize + normalize (+ augmentation for train)

    def __len__(self):
        """Number of images."""
        return len(self.items)

    def __getitem__(self, index):
        """One sample: (image tensor 3 x H x W, label)."""
        path, label = self.items[index]
        return self.transform(load_rgb(path)), torch.tensor(label, dtype=torch.long)


def group_frames_by_recording(items):
    """{recording: [(frame_number, path, label), ...]} with frames in time order."""
    recordings = {}  # recording name -> list of its frames
    for path, label in items:
        recording, frame_number = recording_id(path)
        recordings.setdefault(recording, []).append((frame_number, path, label))
    for frames in recordings.values():
        frames.sort(key=lambda frame: frame[0])
    return recordings


class FrameSequenceDataset(Dataset):
    """One sample = seq_len consecutive frames of one recording (T, 3, H, W) + label.

    DDD frames are numbered inside each recording (A0001, A0002, ...), so sorting by that
    number gives back the order in time.
    """

    def __init__(self, items, transform, seq_len=8, stride=4):
        """Cut every recording into windows of seq_len frames, a new window every `stride` frames."""
        self.transform = transform
        self.windows = []  # list of ([paths of seq_len frames], label)

        recordings = group_frames_by_recording(items)
        for recording in sorted(recordings):
            frames = recordings[recording]
            # A new window starts every `stride` frames
            for start in range(0, len(frames) - seq_len + 1, stride):
                window = frames[start:start + seq_len]  # seq_len consecutive frames
                paths = [frame[1] for frame in window]
                labels = [frame[2] for frame in window]
                self.windows.append((paths, int(round(np.mean(labels)))))

    def __len__(self):
        """Number of sequences."""
        return len(self.windows)

    def __getitem__(self, index):
        """One sample: (frames tensor T x 3 x H x W, label)."""
        paths, label = self.windows[index]
        frames = torch.stack([self.transform(load_rgb(p)) for p in paths])
        return frames, torch.tensor(label, dtype=torch.long)


def get_image_transforms(image_size, is_train):
    """Resize + normalize like ImageNet; for training also random flips, light changes, rotation."""
    from torchvision import transforms

    mean = [0.485, 0.456, 0.406]  # ImageNet statistics, the pretrained CNN expects them
    std = [0.229, 0.224, 0.225]

    steps = [transforms.Resize((image_size, image_size))]  # image transformations, applied in this order
    if is_train:
        steps.append(transforms.RandomHorizontalFlip(p=0.5))
        steps.append(transforms.ColorJitter(brightness=0.25, contrast=0.25))
        steps.append(transforms.RandomRotation(degrees=10))
    steps.append(transforms.ToTensor())
    steps.append(transforms.Normalize(mean=mean, std=std))
    return transforms.Compose(steps)


def take_random(items, max_items, seed):
    """At most max_items random elements (all of them if max_items is None)."""
    if max_items is None or len(items) <= max_items:
        return items
    return random.Random(seed).sample(items, max_items)


def take_recordings(items, max_items, seed):
    """At most ~max_items frames, taken as the first frames of each recording (so they stay consecutive)."""
    recordings = group_frames_by_recording(items)
    names = sorted(recordings)  # recording names
    random.Random(seed).shuffle(names)
    # at least 16 frames per recording, so every recording still gives full sequences
    per_recording = max(16, max_items // max(1, len(names)))

    chosen = []  # selected (path, label) pairs
    for name in names:
        for _, path, label in recordings[name][:per_recording]:
            chosen.append((path, label))
        if len(chosen) >= max_items:
            break
    return chosen


def positive_ratio(items):
    """Share of label-1 images (to see if the classes are balanced)."""
    if not items:
        return 0.0
    return float(np.mean([label for _, label in items]))


def load_image_dataloaders(data_dir, sequential, image_size, batch_size, val_ratio, test_ratio, seed,
                           seq_len=8, stride=4, max_images=None, num_workers=2, augment=True):
    """Build train/val/test DataLoaders from an image folder.

    sequential=False -> single images (CNN), True -> frame sequences (CNN + LSTM).
    max_images limits the amount of data (faster runs on CPU and for the sanity check).
    Returns (loaders, info) where info is a dict with split sizes, written to the logs.
    """
    items = collect_labeled_images(data_dir)  # all labelled images
    splits, split_mode = split_by_subject(items, val_ratio, test_ratio, seed)  # images of train / val / test + how they were split

    if max_images is not None:
        small = max(1, max_images // 4)  # val and test get a quarter of the train limit
        limits = {"train": max_images, "val": small, "test": small}
        for name, limit in limits.items():
            if sequential:
                splits[name] = take_recordings(splits[name], limit, seed)
            else:
                splits[name] = take_random(splits[name], limit, seed)

    train_transform = get_image_transforms(image_size, is_train=augment)  # with augmentation
    eval_transform = get_image_transforms(image_size, is_train=False)  # only resize + normalize

    datasets = {}  # train / val / test datasets
    for name in ("train", "val", "test"):
        transform = train_transform if name == "train" else eval_transform
        if sequential:
            datasets[name] = FrameSequenceDataset(splits[name], transform, seq_len=seq_len, stride=stride)
        else:
            datasets[name] = ImageClassificationDataset(splits[name], transform)

    loaders = {}
    for name, dataset in datasets.items():
        loaders[name] = DataLoader(dataset, batch_size=batch_size, shuffle=(name == "train"),
                                   num_workers=num_workers)

    info = {"split_mode": split_mode, "n_images_total": len(items)}  # split statistics, written to the log
    for name in ("train", "val", "test"):
        info[f"n_{name}"] = len(datasets[name])
    for name in ("train", "val", "test"):
        info[f"pos_ratio_{name}"] = positive_ratio(splits[name])
    return loaders, info
