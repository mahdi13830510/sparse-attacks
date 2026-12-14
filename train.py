"""Training of the clean ResNet-18: one epoch and the loop over epochs."""
import time

import torch
import torch.nn.functional as F

from test import evaluate
from utils import append_json_line, save_checkpoint


def train_one_epoch(model, loader, optimizer, device, scheduler=None):
    """Train the model for one epoch.

    Args:
        model (nn.Module): Network to train. It is switched to train mode.
        loader (DataLoader): Yields mini-batches (x, y); x has shape (B, 3, 32, 32).
        optimizer (torch.optim.Optimizer): Optimiser over model.parameters().
        device (str): "cpu" or "cuda".
        scheduler (optional): Learning-rate scheduler, stepped once per iteration.

    Returns:
        tuple[float, float]: Mean training loss and mean gradient norm over the epoch.
    """
    model.train()
    total, grad_norm, n_batches = 0.0, 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        # max_norm=inf only measures the norm, nothing is clipped
        grad_norm += torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf")).item()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        total += loss.item() * x.size(0)
        n_batches += 1
    return total / (n_batches * loader.batch_size), grad_norm / n_batches


def fit(model, train_loader, val_loader, test_loader, args, device):
    """Train with SGD + Nesterov momentum, linear warm-up and cosine decay.

    The learning rate is stepped every iteration. After each epoch the
    train loss, val/test loss and accuracy, learning rate, gradient norm
    and wall-clock time are appended to results/train_log.jsonl. The
    checkpoint with the best validation accuracy is kept.

    Args:
        model (nn.Module): Model to train.
        train_loader, val_loader, test_loader (DataLoader): Data splits.
        args (Namespace): Needs lr, momentum, weight_decay, epochs,
            warmup_epochs, checkpoint and results_dir.
        device (str): "cpu" or "cuda".
    """
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum,
                          nesterov=True, weight_decay=args.weight_decay)
    iters = len(train_loader)
    warm = args.warmup_epochs * iters
    sched = torch.optim.lr_scheduler.SequentialLR(opt, [
        torch.optim.lr_scheduler.LinearLR(opt, start_factor=1 / warm, total_iters=warm),
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * iters - warm)],
        milestones=[warm])
    log = f"{args.results_dir}/train_log.jsonl"
    best = 0.0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        lr = opt.param_groups[0]["lr"]
        train_loss, gnorm = train_one_epoch(model, train_loader, opt, device, sched)
        val_loss, val_acc = evaluate(model, val_loader, device)
        test_loss, test_acc = evaluate(model, test_loader, device)
        rec = dict(epoch=epoch, lr_start=lr, train_loss=train_loss, val_loss=val_loss,
                   val_acc=val_acc, test_loss=test_loss, test_acc=test_acc,
                   grad_norm=gnorm, seconds=time.time() - t0)
        append_json_line(log, rec)
        print(rec, flush=True)
        if val_acc > best:
            best = val_acc
            save_checkpoint(args.checkpoint, model, opt, epoch)
