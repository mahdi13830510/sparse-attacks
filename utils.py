"""Seeding, logging and checkpoint helpers."""
import json
import os
import random

import numpy as np
import torch


def set_seed(seed):
    """Seed Python, NumPy and PyTorch.

    Args:
        seed (int): The seed.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_checkpoint(path, model, optimizer, epoch):
    """Save the model weights and the training state to a file.

    Args:
        path (str): Output file.
        model (nn.Module): Model whose state_dict is saved.
        optimizer (Optimizer): Optimiser whose state_dict is saved.
        epoch (int): Last finished epoch.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "epoch": epoch}, path)


def load_checkpoint(path, model, optimizer=None, device="cpu"):
    """Load a file written by save_checkpoint into an existing model.

    Args:
        path (str): Checkpoint file.
        model (nn.Module): Model with the same architecture.
        optimizer (Optimizer | None): Filled in only when resuming training.
        device (str): Device to map the tensors to.

    Returns:
        int: The epoch stored in the checkpoint.
    """
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt["epoch"]


def append_json_line(path, record):
    """Append one dict as a JSON line to a log file.

    Args:
        path (str): Log file (created if missing).
        record (dict): Values to write.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def read_json_lines(path):
    """Read a file written by append_json_line.

    Args:
        path (str): Log file.

    Returns:
        list[dict]: One dict per line.
    """
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]
