"""Small helpers: reproducible seeding, parameter counting, plotting curves.
(Same as the Highway assignment's utils.py, only the default plot titles differ.)

The plots are what goes into your report: reading the train vs val curves tells
you overfitting vs underfitting, and the plain-vs-residual overlay is the figure
that shows the degradation problem.
"""

import random

import numpy as np
import torch
import matplotlib.pyplot as plt


def set_seed(seed=42):
    """Make a run reproducible: same seed -> same split, same init, same result."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_parameters(model):
    """Number of trainable weights -- handy for the plain-vs-residual comparison."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def plot_history(history, title="ResNet-56", save_path=None):
    """Plot train/val loss and accuracy side by side for a single run."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(11, 4))

    ax_loss.plot(epochs, history["train_loss"], label="train")
    ax_loss.plot(epochs, history["val_loss"], label="val")
    ax_loss.set_xlabel("epoch"); ax_loss.set_ylabel("loss")
    ax_loss.set_title("Loss"); ax_loss.legend(); ax_loss.grid(alpha=0.3)

    ax_acc.plot(epochs, history["train_acc"], label="train")
    ax_acc.plot(epochs, history["val_acc"], label="val")
    ax_acc.set_xlabel("epoch"); ax_acc.set_ylabel("accuracy")
    ax_acc.set_title("Accuracy"); ax_acc.legend(); ax_acc.grid(alpha=0.3)

    fig.suptitle(title)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
        print(f"saved plot to {save_path}")
    return fig


def plot_comparison(histories, metric="val_acc", title="Plain vs Residual", save_path=None):
    """Overlay one metric from several runs on one axis.

    histories: dict like {"resnet-56": hist1, "plain-56": hist2, ...}
    This is the key figure: plain-56 degrades, residual-56 trains well.
    """
    fig, ax = plt.subplots(figsize=(7, 5))
    for label, hist in histories.items():
        epochs = range(1, len(hist[metric]) + 1)
        ax.plot(epochs, hist[metric], label=label)
    ax.set_xlabel("epoch"); ax.set_ylabel(metric)
    ax.set_title(title); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
        print(f"saved plot to {save_path}")
    return fig


if __name__ == "__main__":
    set_seed(42)
    fake = {
        "train_loss": [2.3, 1.8, 1.4, 1.1, 0.9],
        "val_loss":   [2.3, 1.9, 1.6, 1.5, 1.5],
        "train_acc":  [0.1, 0.35, 0.5, 0.62, 0.70],
        "val_acc":    [0.1, 0.33, 0.45, 0.50, 0.52],
    }
    plot_history(fake, save_path="curves_demo.png")
    plot_comparison({"resnet-56": fake, "plain-56": fake}, save_path="compare_demo.png")
    print("OK: utils run and plots saved.")
