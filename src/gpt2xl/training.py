"""
training.py -- The pieces of the training loop: optimizer, learning rate, one optimization step,
evaluation and checkpoints.

    every step:  learning rate from the schedule
                 grad_accum x (micro-batch -> forward in bf16 -> loss / grad_accum -> backward)
                 gradient norm clipped to 1 -> AdamW step

  * AdamW (betas 0.9 and 0.95), weight decay 0.1 on the matrices only: the biases and the LayerNorm gains
    are not pulled towards 0, as in GPT-3;
  * learning rate: linear warmup up to max_lr, then cosine decay down to min_lr;
  * gradient accumulation: the gradients of several micro-batches add up before one step, which trains
    with batches of ~0.5 M tokens (GPT-3 small) on a device that holds only a few sequences at once;
  * bf16 autocast: the matrix products run in 16 bits, the weights and the optimizer stay in 32 bits.
"""
import math
import os
from dataclasses import asdict

import torch


def configure_optimizer(model, lr, weight_decay=0.1, betas=(0.9, 0.95), eps=1e-8):
    """AdamW with weight decay on the matrices (embeddings and linear weights) only.

    Args:
        model (nn.Module): the model, already on its device.
        lr (float): learning rate (the schedule sets it again at every step).
        weight_decay (float): weight decay of the matrices.
        betas (tuple): Adam's averaging factors for the gradient and for its square.
        eps (float): Adam's epsilon, which avoids dividing by 0.

    Returns:
        torch.optim.AdamW: the optimizer (fused into one kernel on CUDA), with two groups: matrices, then the rest.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [{"params": [p for p in params if p.dim() >= 2], "weight_decay": weight_decay},
              {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=eps, fused=params[0].is_cuda)


def lr_at(step, max_lr, min_lr, warmup_steps, max_steps):
    """Learning rate of a step: linear warmup up to max_lr, then cosine decay down to min_lr at max_steps.

    Args:
        step (int): index of the step, from 0.
        max_lr (float): learning rate at the end of the warmup.
        min_lr (float): learning rate at max_steps and after.
        warmup_steps (int): length of the warmup, in steps.
        max_steps (int): step where the decay ends.

    Returns:
        float: the learning rate.
    """
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / (max_steps - warmup_steps)          # 0 -> 1 during the decay
    return min_lr + 0.5 * (1 + math.cos(math.pi * progress)) * (max_lr - min_lr)


def train_step(model, optimizer, loader, lr, grad_accum=1, device="cpu", dtype=None, clip=1.0):
    """One optimization step: grad_accum micro-batches, gradient clipping, then the AdamW update.

    Args:
        model (GPT): the model, in training mode.
        optimizer (torch.optim.Optimizer): its optimizer.
        loader (TokenLoader): source of the micro-batches.
        lr (float): learning rate of this step.
        grad_accum (int): micro-batches whose gradients add up before the update.
        device (str): device of the model.
        dtype (torch.dtype or None): autocast dtype, e.g. torch.bfloat16; None: float32.
        clip (float): largest norm of the gradient; a larger gradient is scaled down to it.

    Returns:
        tuple: (loss, grad_norm): mean loss of the micro-batches, and the gradient norm before clipping.
    """
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.zero_grad(set_to_none=True)
    loss_sum = 0.0
    for _ in range(grad_accum):
        x, y = (t.to(device, non_blocking=True) for t in loader.next_batch())
        with torch.autocast(torch.device(device).type, dtype=dtype or torch.float32, enabled=dtype is not None):
            _, loss = model(x, y)
        (loss / grad_accum).backward()                  # the gradients of the micro-batches add up
        loss_sum += loss.detach()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    optimizer.step()
    return (loss_sum / grad_accum).item(), norm.item()


@torch.no_grad()
def evaluate(model, loader, num_batches, device="cpu", dtype=None):
    """Mean loss over the first num_batches batches of the loader: the same batches at every call.

    Args:
        model (GPT): the model; it is switched to evaluation mode, then restored.
        loader (TokenLoader): source of the batches, usually the validation split.
        num_batches (int): number of batches.
        device (str): device of the model.
        dtype (torch.dtype or None): autocast dtype; None: float32.

    Returns:
        float: the mean loss.
    """
    was_training = model.training
    model.eval()
    loader.reset()
    total = 0.0
    for _ in range(num_batches):
        x, y = (t.to(device) for t in loader.next_batch())
        with torch.autocast(torch.device(device).type, dtype=dtype or torch.float32, enabled=dtype is not None):
            total += model(x, y)[1]
    model.train(was_training)
    return (total / num_batches).item()


def save_checkpoint(path, model, optimizer, step, loader):
    """Saves everything needed to resume the training exactly: weights, AdamW state, step, loader position.

    The file is written under a temporary name, then renamed: an interrupted save never leaves a broken file.

    Args:
        path (str or Path): file to write.
        model (GPT): the model.
        optimizer (torch.optim.Optimizer): its optimizer.
        step (int): number of steps done, which is the next step to run.
        loader (TokenLoader): the training loader.
    """
    tmp = f"{path}.tmp"
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step,
                "loader": loader.state(), "config": asdict(model.config)}, tmp)
    os.replace(tmp, path)


def load_checkpoint(path, model, optimizer=None, loader=None):
    """Restores a checkpoint written by save_checkpoint.

    Args:
        path (str or Path): the checkpoint.
        model (GPT): model of the same configuration, whose weights are replaced.
        optimizer (torch.optim.Optimizer or None): optimizer whose state is replaced; None: left out.
        loader (TokenLoader or None): training loader moved to the saved position; None: left out.

    Returns:
        int: the step to resume from.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if loader is not None:
        loader.load_state(checkpoint["loader"])
    return checkpoint["step"]
