from __future__ import annotations

import copy
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .utils import fingerprint, read_json, write_json


class BasePredictor(nn.Module):
    def __init__(self, inputs, classes, hidden=64, dropout=0.5, linear=False):
        super().__init__()
        self.layers = (nn.Linear(inputs, classes) if linear else nn.Sequential(
            nn.Linear(inputs, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, classes)))

    def forward(self, x):
        return self.layers(x)


def seed_everything(seed, threads=4):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def choose_device(request):
    if request == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(request)


def train_predictor(x, train_indices, train_labels, validation_indices, validation_labels,
                    classes, model_name, config, seed, directory):
    """Only training samples enter optimizer/BatchNorm; validation selects checkpoints."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    linear = model_name.startswith("linear")
    epochs = config["linear_epochs"] if linear else config["mlp_epochs"]
    training_config = {k: config[k] for k in ["hidden_channels", "dropout", "learning_rate", "weight_decay", "device", "threads"]}
    key = fingerprint(x, train_indices, train_labels, validation_indices, validation_labels,
                      training_config, seed, model_name, epochs, classes, "train_v1")
    checkpoint_path = directory / f"{model_name}.pt"
    metadata_path = directory / f"{model_name}.json"
    seed_everything(seed, config["threads"])
    device = choose_device(config["device"])
    model = BasePredictor(x.shape[1], classes, config["hidden_channels"], config["dropout"], linear).to(device)
    features = torch.as_tensor(x, dtype=torch.float32, device=device)
    if metadata_path.exists() and checkpoint_path.exists() and read_json(metadata_path).get("fingerprint") == key:
        model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
        metadata = read_json(metadata_path)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
        train_x = features[torch.as_tensor(train_indices, device=device)]
        train_y = torch.as_tensor(train_labels, dtype=torch.long, device=device)
        val_x = features[torch.as_tensor(validation_indices, device=device)]
        val_y = torch.as_tensor(validation_labels, dtype=torch.long, device=device)
        best_accuracy, best_loss, best_epoch, best_state = -1.0, float("inf"), -1, None
        history = []
        started = time.perf_counter()
        for epoch in range(epochs):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(train_x), train_y)
            loss.backward()
            optimizer.step()
            model.eval()
            with torch.no_grad():
                logits = model(val_x)
                accuracy = float((logits.argmax(dim=1) == val_y).float().mean().item())
                val_loss = float(nn.functional.cross_entropy(logits, val_y).item())
            if accuracy > best_accuracy or (accuracy == best_accuracy and val_loss < best_loss):
                best_accuracy, best_loss, best_epoch = accuracy, val_loss, epoch + 1
                best_state = copy.deepcopy(model.state_dict())
            history.append({"epoch": epoch + 1, "train_loss": float(loss.item()), "validation_accuracy": accuracy, "validation_loss": val_loss})
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        if best_state is None:
            raise ValueError("Training requires at least one epoch")
        model.load_state_dict(best_state)
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, checkpoint_path)
        metadata = {"fingerprint": key, "best_epoch": best_epoch, "validation_accuracy": best_accuracy,
                    "training_seconds": elapsed, "parameters": sum(p.numel() for p in model.parameters()),
                    "device": str(device), "seed": seed, "epochs": epochs, "history": history}
        write_json(metadata_path, metadata)
    model.eval()
    with torch.no_grad():
        probabilities = model(features).softmax(dim=1).cpu().numpy()
    return probabilities, model, metadata


def infer(model, x):
    model.eval()
    device = next(model.parameters()).device
    with torch.no_grad():
        return model(torch.as_tensor(x, dtype=torch.float32, device=device)).softmax(dim=1).cpu().numpy()

