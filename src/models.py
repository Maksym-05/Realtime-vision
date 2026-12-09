"""The models: MLP on features, CNN on eye crops, CNN + LSTM on frame sequences."""

import torch.nn as nn
from torchvision import models

class FeatureMLP(nn.Module):
    """Small fully connected network on the geometric features of one frame."""

    def __init__(self, input_dim, num_classes=2, hidden_dims=(64, 32), dropout=0.2):
        """Build the layers: Linear -> LayerNorm -> ReLU -> Dropout for every hidden size, then the output layer."""
        super().__init__()
        layers = []  # joined into one nn.Sequential below
        size_in = input_dim  # number of inputs of the next layer
        for size_out in hidden_dims:
            layers.append(nn.Linear(size_in, size_out))
            # LayerNorm instead of BatchNorm: works also for a single frame (batch size 1)
            layers.append(nn.LayerNorm(size_out))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(dropout) if dropout > 0 else nn.Identity())
            size_in = size_out
        layers.append(nn.Linear(size_in, num_classes))  # one output (logit) per class
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        # x: (batch, features)
        """x: (batch, features) -> class scores (batch, classes)."""
        return self.net(x)


def load_mobilenet(pretrained):
    """MobileNetV3-Small, with ImageNet weights if pretrained=True."""
    weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    return models.mobilenet_v3_small(weights=weights)


class EyeCNN(nn.Module):
    """MobileNetV3 with a new last layer for our classes (eye open / closed)."""

    def __init__(self, num_classes=2, pretrained=False, dropout=0.2):
        """Take MobileNetV3 and put a new last layer for our classes."""
        super().__init__()
        self.model = load_mobilenet(pretrained)  # MobileNetV3-Small

        # Replace the last layer (1000 ImageNet classes) with a layer for our classes
        last_layer_inputs = self.model.classifier[-1].in_features
        self.model.classifier[-1] = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(last_layer_inputs, num_classes),
        )

    def forward(self, x):
        # x: (batch, 3, height, width)
        """x: (batch, 3, height, width) -> class scores (batch, classes)."""
        return self.model(x)


class CNNLSTM(nn.Module):
    """CNN + LSTM: the CNN turns every frame into a feature vector, the LSTM looks at how they change in time."""

    def __init__(self, num_classes=2, hidden_dim=128, num_layers=1, pretrained=False,
                 freeze_backbone=False, dropout=0.2):
        """CNN without its classifier as the frame encoder, then an LSTM and a linear layer."""
        super().__init__()
        backbone = load_mobilenet(pretrained)

        # CNN part without its classifier: image -> vector of 576 numbers
        self.encoder = nn.Sequential(backbone.features, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.embed_dim = backbone.classifier[0].in_features  # 576 for MobileNetV3-Small
        if freeze_backbone:
            # Train only the LSTM and the head, keep the CNN weights as they are
            for param in self.encoder.parameters():
                param.requires_grad = False

        # PyTorch uses dropout between LSTM layers only, so it makes sense only with 2+ layers
        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(self.embed_dim, hidden_dim, num_layers=num_layers,  # reads the frame vectors one after another
                            batch_first=True, dropout=lstm_dropout)
        self.head = nn.Sequential(  # LSTM output -> class scores
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        # x: (batch, frames, 3, height, width)
        """x: (batch, frames, 3, height, width) -> class scores (batch, classes)."""
        batch, frames, channels, height, width = x.shape

        # Run the CNN on all frames at once, then put them back into sequences
        all_frames = x.reshape(batch * frames, channels, height, width)
        features = self.encoder(all_frames).reshape(batch, frames, -1)

        outputs, _ = self.lstm(features)
        return self.head(outputs[:, -1, :])  # decision after the last frame


def build_model(model_type, task, input_dim, num_classes, cfg, disable_dropout=False):
    """Create the model chosen with --model, with settings from the 'models' part of config.yaml.

    mlp = MLP on features, cnn = CNN on eye crops, cnn_lstm = CNN + LSTM on frame sequences.
    """
    models_cfg = cfg["models"]  # "models" part of config.yaml
    # The sanity check turns dropout off, so the model can memorize one batch
    def dropout_of(settings):
        """Dropout from the settings, or 0 during the sanity check."""
        return 0.0 if disable_dropout else settings.get("dropout", 0.2)

    # ImageNet weights: on in config, unless switched off with --no-pretrained
    no_pretrained = cfg.get("_runtime", {}).get("no_pretrained", False)

    if model_type == "mlp":
        settings = models_cfg["fatigue_mlp" if task == "fatigue" else "posture_mlp"]
        return FeatureMLP(input_dim, num_classes, hidden_dims=settings["hidden_dims"],
                                dropout=dropout_of(settings))

    if model_type == "cnn":
        settings = models_cfg["cnn"]
        return EyeCNN(num_classes=num_classes,
                                 pretrained=settings.get("pretrained", False) and not no_pretrained,
                                 dropout=dropout_of(settings))

    if model_type == "cnn_lstm":
        settings = models_cfg["cnn_lstm"]
        return CNNLSTM(num_classes=num_classes, hidden_dim=settings["hidden_dim"],
                       num_layers=settings["num_layers"],
                       pretrained=settings.get("pretrained", False) and not no_pretrained,
                       freeze_backbone=settings.get("freeze_backbone", False),
                       dropout=dropout_of(settings))

    raise ValueError(f"Unknown model_type '{model_type}'. Expected one of: mlp, cnn, cnn_lstm.")
