"""Training: sanity check (overfit one batch) or normal training with checkpoints.

    python -m src.train --task fatigue --model mlp --sanity-check      # face features + MLP
    python -m src.train --task posture --model mlp --sanity-check      # body features + MLP
    python -m src.train --task eyes --model cnn --data-dir data/raw/eyes --sanity-check        # CNN on eye crops
    python -m src.train --task fatigue --model cnn_lstm --data-dir data/raw/ddd --sanity-check # CNN + LSTM

--sanity-check: the model must memorize ONE batch (loss -> ~0, accuracy -> 1.0). If it can,
the model, the loss, the gradients and the logging work.
Without it: normal training; best and last checkpoints are saved in checkpoints/.
Every run writes logs/<run>/ : a .txt log, metrics.csv, hparams.json and TensorBoard files.
"""

import argparse
import csv
from datetime import datetime
import json

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import torch
import torch.nn as nn

from src.config import load_config, resolve_path, set_seed
from src.data import load_feature_dataloaders, load_image_dataloaders
from src.models import build_model

def compute_classification_metrics(y_true, y_probs):
    """Accuracy, F1 (macro) and ROC-AUC from class probabilities."""
    y_true = np.asarray(y_true)
    y_probs = np.asarray(y_probs)
    y_pred = np.argmax(y_probs, axis=1)  # predicted class = the most probable one

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }

    # ROC-AUC needs both classes in y_true; a tiny batch can contain only one
    try:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_probs[:, 1]))
    except ValueError:
        metrics["roc_auc"] = 0.0
    return metrics


class RunLogger:
    """Saves one run: a readable .txt log, metrics.csv, hparams.json and TensorBoard (+ HPARAMS tab)."""

    def __init__(self, logs_root, run_name, hparams, use_tensorboard=True, log_filename="run_log.txt"):
        """Create the run folder, save the hyperparameters and open TensorBoard."""
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")  # e.g. 2026-12-09_10-15-00

        # Every run gets its own folder, e.g. logs/sanity_fatigue_mlp_2026-12-09_10-15-00/
        self.run_dir = logs_root / f"{run_name}_{timestamp}"
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.txt_path = self.run_dir / log_filename   # main log, easy to search
        self.csv_path = self.run_dir / "metrics.csv"  # one row per step / epoch
        self.hparams = hparams                        # settings of this run
        self.tb_writer = None                         # TensorBoard writer (if installed)

        (self.run_dir / "hparams.json").write_text(json.dumps(hparams, indent=2), encoding="utf-8")
        self.log_text(f"=== Experiment Run: {run_name} ({timestamp}) ===")
        self.log_text("Hyperparameters:\n" + json.dumps(hparams, indent=2))
        self.log_text("-" * 60)

        if use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.tb_writer = SummaryWriter(log_dir=str(self.run_dir / "tb"))
            except ImportError:
                self.log_text("[WARN] TensorBoard not installed; skipping TB logging.")

    def log_text(self, message):
        """Append one line with the current time to the .txt log and print it."""
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {message}"
        with open(self.txt_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        print(line)

    def log_metrics(self, step, metrics):
        """Save metrics of one step to the .txt log, metrics.csv and TensorBoard."""
        text = " | ".join(f"{name}={value:.4f}" for name, value in metrics.items())
        self.log_text(f"step={step:04d} | {text}")

        row = {"step": step}  # one row of metrics.csv
        row.update(metrics)
        is_new_file = not self.csv_path.exists()  # write the column names only once
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if is_new_file:
                writer.writeheader()
            writer.writerow(row)

        if self.tb_writer is not None:
            for name, value in metrics.items():
                self.tb_writer.add_scalar(name, value, global_step=step)

    def finalize(self, summary_metrics=None):
        """Write the final results (also to the TensorBoard HPARAMS tab) and close TensorBoard."""
        if summary_metrics:
            self.log_text("-" * 60)
            self.log_text("Final Summary: " + json.dumps(summary_metrics, indent=2))
            if self.tb_writer is not None:
                # TensorBoard HPARAMS accepts only simple values (numbers, text, True/False)
                simple_hparams = {}
                for name, value in self.hparams.items():
                    if isinstance(value, (int, float, str, bool)):
                        simple_hparams[name] = value
                results = {f"hparam/{name}": float(value) for name, value in summary_metrics.items()}
                self.tb_writer.add_hparams(simple_hparams, results)

        if self.tb_writer is not None:
            self.tb_writer.close()


def build_optimizer(model, name, lr, weight_decay):
    """AdamW, Adam or SGD for all model weights."""
    name = name.lower()
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer '{name}'.")


def train_one_epoch(model, loader, criterion, optimizer, device):
    """One pass over the training data. Returns the average loss."""
    model.train()
    loss_sum = 0.0  # sum of losses, for the average
    samples = 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(X), y)
        loss.backward()   # compute gradients
        optimizer.step()  # update weights
        loss_sum += loss.item() * len(y)
        samples += len(y)
    return loss_sum / max(samples, 1)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """Run the model on validation data. Returns (loss, metrics)."""
    model.eval()
    loss_sum = 0.0
    samples = 0
    all_probs = []   # class probabilities of every sample
    all_labels = []  # true labels
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        logits = model(X)  # raw class scores
        loss_sum += criterion(logits, y).item() * len(y)
        samples += len(y)
        all_probs.append(torch.softmax(logits, dim=1).cpu().numpy())
        all_labels.append(y.cpu().numpy())

    metrics = compute_classification_metrics(np.concatenate(all_labels), np.concatenate(all_probs))
    return loss_sum / max(samples, 1), metrics


def run_sanity_check(model, train_loader, optimizer, criterion, logger, device, steps=100):
    """Train many times on ONE batch. Passed = accuracy >= 0.95 and loss < 0.15."""
    logger.log_text("Starting SANITY CHECK: Overfitting a single training batch...")
    X, y = next(iter(train_loader))  # the one batch used for the whole check
    X, y = X.to(device), y.to(device)
    logger.log_text(f"Single batch shape: X={tuple(X.shape)}, y={tuple(y.shape)}")

    model.train()
    loss_value = float("inf")
    accuracy = 0.0
    for step in range(1, steps + 1):
        optimizer.zero_grad()
        logits = model(X)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        loss_value = loss.item()
        accuracy = (logits.argmax(dim=1) == y).float().mean().item()
        if step == 1 or step % 10 == 0 or step == steps:  # log every 10th step
            logger.log_metrics(step, {"sanity/loss": loss_value, "sanity/accuracy": accuracy})

    passed = accuracy >= 0.95 and loss_value < 0.15  # the model memorized the batch
    status = "PASSED" if passed else "WARNING (Did not fully overfit)"
    logger.log_text(f"Sanity Check {status}: final_loss={loss_value:.5f}, final_acc={accuracy:.4f}")
    logger.finalize({"sanity_final_loss": loss_value, "sanity_final_acc": accuracy})
    return passed


def load_image_data(args, cfg, batch_size):
    """Image data for the CNN or CNN + LSTM. Returns (loaders, extra settings for the log)."""
    settings = cfg["models"]["cnn_lstm" if args.model == "cnn_lstm" else "cnn"]
    dataset_cfg = cfg["datasets"][args.task]  # split ratios and image folder
    data_dir = resolve_path(args.data_dir or dataset_cfg["image_dir"])
    image_size = args.image_size or settings["image_size"]
    seq_len = settings.get("seq_len", 1)  # frames per sequence (1 = single images)

    max_images = args.max_images or cfg["training"].get("max_images")  # limit of training images (None = all)
    if args.sanity_check and max_images is None:
        max_images = 2000  # one batch is enough here, no need to load the whole dataset
    num_workers = args.num_workers if args.num_workers is not None else cfg["training"].get("num_workers", 2)

    loaders, data_info = load_image_dataloaders(
        data_dir=data_dir, sequential=(args.model == "cnn_lstm"), image_size=image_size,
        batch_size=batch_size, val_ratio=dataset_cfg["val_split"],
        test_ratio=dataset_cfg.get("test_split", 0.1), seed=cfg["project"]["seed"],
        seq_len=seq_len, stride=settings.get("stride", 4), max_images=max_images,
        num_workers=num_workers, augment=not args.sanity_check)

    extra = {
        "image_size": image_size,
        "seq_len": seq_len,
        "pretrained": bool(settings.get("pretrained")) and not args.no_pretrained,
        "data_dir": str(data_dir),
        "max_images": max_images if max_images is not None else "all",
    }
    for key, value in data_info.items():
        extra["data_" + key] = value
    return loaders, extra


def load_feature_data(args, cfg, batch_size):
    """Data for the MLP on MediaPipe features. Returns (loaders, scaler, number of features)."""
    csv_path = resolve_path(cfg["paths"]["processed_data_dir"]) / f"{args.task}_features.csv"
    if not csv_path.exists():
        raise SystemExit(f"{csv_path} not found. Create it with: python -m src.features --task {args.task}")
    return load_feature_dataloaders(csv_path=csv_path, task=args.task, batch_size=batch_size,
                                    val_split=cfg["datasets"][args.task]["val_split"],
                                    seed=cfg["project"]["seed"])


def check_arguments(args):
    """Stop early on task / model combinations that make no sense."""
    if args.task == "eyes" and args.model != "cnn":
        raise SystemExit("Task 'eyes' is trained with --model cnn.")
    if args.model == "cnn" and args.task != "eyes":
        raise SystemExit("--model cnn is trained on eye crops: run it with --task eyes.")
    if args.model == "cnn_lstm" and args.task != "fatigue":
        raise SystemExit("--model cnn_lstm uses DDD face frames: run it with --task fatigue.")


def train_model(model, loaders, criterion, optimizer, logger, device, args, cfg, hparams, scaler, epochs):
    """Training loop with early stopping. Saves <task>_<model>_last.pt every epoch and _best.pt by val F1."""
    checkpoint_dir = resolve_path(cfg["paths"]["checkpoints_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_path = checkpoint_dir / f"{args.task}_{args.model}_best.pt"
    last_path = checkpoint_dir / f"{args.task}_{args.model}_last.pt"

    best_val_f1 = -1.0  # best validation F1 so far
    patience = cfg["training"]["early_stopping_patience"]  # epochs without improvement before we stop
    epochs_without_improvement = 0

    logger.log_text(f"Training {args.task} ({args.model}) on device={device} | samples={len(loaders['train'].dataset)}")
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, loaders["train"], criterion, optimizer, device)
        val_loss, val_metrics = evaluate(model, loaders["val"], criterion, device)
        logger.log_metrics(epoch, {
            "train/loss": train_loss,
            "val/loss": val_loss,
            "val/accuracy": val_metrics["accuracy"],
            "val/f1_macro": val_metrics["f1_macro"],
            "val/roc_auc": val_metrics["roc_auc"],
        })

        # Everything needed to use or continue the model later (the demo reads this file)
        checkpoint = {
            "epoch": epoch,
            "task": args.task,
            "model_type": args.model,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_mean": scaler.mean_ if scaler is not None else None,    # feature normalization
            "scaler_scale": scaler.scale_ if scaler is not None else None,
            "val_f1_macro": val_metrics["f1_macro"],
            "hparams": hparams,
        }
        torch.save(checkpoint, last_path)

        if val_metrics["f1_macro"] > best_val_f1:
            best_val_f1 = val_metrics["f1_macro"]
            epochs_without_improvement = 0
            torch.save(checkpoint, best_path)
            logger.log_text(f"  -> Saved new best checkpoint ({best_path.name}, val_f1={best_val_f1:.4f})")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                logger.log_text(f"Early stopping triggered at epoch {epoch}.")
                break

    logger.finalize({"best_val_f1_macro": best_val_f1})


def run_training(args):
    """Load data, build the model, then run the sanity check or the normal training."""
    check_arguments(args)
    cfg = load_config(args.config)
    set_seed(cfg["project"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # GPU if available
    if args.no_pretrained:
        cfg["_runtime"] = {"no_pretrained": True}

    # Command-line values win over config.yaml
    batch_size = args.batch_size or cfg["training"]["batch_size"]
    epochs = args.epochs or cfg["training"]["epochs"]
    lr = args.lr or cfg["training"]["learning_rate"]
    optimizer_name = args.optimizer or cfg["training"]["optimizer"]
    weight_decay = 0.0 if args.sanity_check else cfg["training"]["weight_decay"]  # no regularization when memorizing one batch

    scaler = None   # feature normalization (only for the MLP)
    extra = {}      # extra settings written to the log
    if args.model == "mlp":
        loaders, scaler, input_dim = load_feature_data(args, cfg, batch_size)
    else:
        loaders, extra = load_image_data(args, cfg, batch_size)
        input_dim = 0

    model = build_model(model_type=args.model, task=args.task, input_dim=input_dim,
                        num_classes=cfg["datasets"][args.task]["num_classes"], cfg=cfg,
                        disable_dropout=args.sanity_check).to(device)
    criterion = nn.CrossEntropyLoss()  # standard loss for classification
    optimizer = build_optimizer(model, optimizer_name, lr=lr, weight_decay=weight_decay)

    hparams = {  # settings of this run, saved to hparams.json
        "task": args.task,
        "model": args.model,
        "sanity_check": args.sanity_check,
        "batch_size": batch_size,
        "epochs": epochs,
        "learning_rate": lr,
        "optimizer": optimizer_name,
        "weight_decay": weight_decay,
        "loss": "CrossEntropyLoss",
        "input_dim": input_dim,
        "device": str(device),
    }
    hparams.update(extra)

    kind = "sanity" if args.sanity_check else "train"
    logger = RunLogger(
        logs_root=resolve_path(cfg["paths"]["logs_dir"]),
        run_name=f"{kind}_{args.task}_{args.model}",
        hparams=hparams,
        use_tensorboard=cfg["training"]["use_tensorboard"],
        log_filename="sanity_check.txt" if args.sanity_check else "train_log.txt",
    )

    if args.sanity_check:
        steps = args.sanity_steps or cfg["training"]["sanity_check_steps"]  # training steps on the one batch
        run_sanity_check(model, loaders["train"], optimizer, criterion, logger, device, steps=steps)
    else:
        train_model(model, loaders, criterion, optimizer, logger, device, args, cfg, hparams, scaler, epochs)


def parse_args():
    """Command-line options. Values not given here are taken from config.yaml."""
    parser = argparse.ArgumentParser(description="Train or sanity-check the fatigue / posture models.")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--task", choices=["fatigue", "posture", "eyes"], required=True,
                        help="fatigue = DDD faces, posture = sitting posture, eyes = eye crops")
    parser.add_argument("--model", choices=["mlp", "cnn", "cnn_lstm"], default="mlp",
                        help="mlp = MLP on MediaPipe features, cnn = CNN on eye crops, cnn_lstm = CNN + LSTM on frame sequences")
    parser.add_argument("--data-dir", type=str, default=None, help="Image folder for cnn / cnn_lstm")
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--max-images", type=int, default=None, help="Limit of training images (faster on CPU)")
    parser.add_argument("--num-workers", type=int, default=None, help="Processes loading images (0 = none)")
    parser.add_argument("--no-pretrained", action="store_true", help="Do not download ImageNet weights")
    parser.add_argument("--sanity-check", action="store_true", help="Overfit one batch and save the logs")
    parser.add_argument("--sanity-steps", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--optimizer", type=str, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    run_training(parse_args())
