"""Training loop for ResNet-56 on CIFAR10.

Same standard PyTorch loop as the Highway assignment:
    forward -> loss -> backward -> step -> zero grad
plus per-epoch validation and a saved checkpoint of the best model.

The ONLY things changed from Highway's train.py are the hyperparameters, to
match the paper's CIFAR recipe (Section 4.2):
    - SGD, lr 0.1, momentum 0.9, weight_decay 1e-4   (Highway used wd 5e-4)
    - lr divided by 10 at ~50% and ~75% of training  (paper: 32k & 48k of 64k
      iterations)  -> MultiStepLR  (Highway used a cosine schedule)
    - ~182 epochs  (paper's 64k iterations at batch 128 over the 45k train split)

Note on BatchNorm: evaluate() calls model.eval(), so BN uses its running stats
at validation/test time (the train/eval trap from Lecture 5). train_one_epoch()
calls model.train(). Getting these two right is required for sane val numbers.
"""

import torch
import torch.nn as nn


@torch.no_grad()  # no gradients needed when just measuring
def evaluate(model, loader, device, criterion):
    """Return (average loss, accuracy) over a loader. Used for val and test."""
    model.eval()  # eval mode -> BatchNorm uses running stats, not batch stats
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += loss.item() * x.size(0)
        correct += (logits.argmax(dim=1) == y).sum().item()  # top-1 predictions
        total += x.size(0)
    return total_loss / total, correct / total


def train_one_epoch(model, loader, device, criterion, optimizer):
    """Run one pass over the training data. Returns (avg loss, accuracy)."""
    model.train()  # train mode -> BatchNorm uses batch stats and updates running stats
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)

        logits = model(x)             # 1. forward
        loss = criterion(logits, y)   # 2. loss  (softmax + cross-entropy inside)

        optimizer.zero_grad()         # 3. clear old gradients
        loss.backward()               # 4. backward -> fills .grad on every weight
        optimizer.step()              # 5. step     -> optimizer nudges the weights

        total_loss += loss.item() * x.size(0)
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += x.size(0)
    return total_loss / total, correct / total


def fit(
    model,
    train_loader,
    val_loader,
    device,
    epochs=182,          # paper: 64k iters / (45k/128 iters per epoch) ~= 182
    lr=0.1,
    weight_decay=1e-4,   # paper's CIFAR value (Highway used 5e-4)
    momentum=0.9,
    ckpt_path="best_model.pt",
):
    """Full training run. Trains for `epochs`, validates each epoch, and saves
    the best model (by val accuracy) to `ckpt_path`. Returns a history dict."""
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay
    )
    # Paper's step schedule: divide lr by 10 at ~50% and ~75% of training.
    # (32k/64k = 0.5, 48k/64k = 0.75). gamma=0.1 is the "divide by 10".
    milestones = [int(0.5 * epochs), int(0.75 * epochs)]
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=milestones, gamma=0.1
    )

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, device, criterion, optimizer
        )
        va_loss, va_acc = evaluate(model, val_loader, device, criterion)
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)

        # Save the best model so a Colab disconnect never loses your best run.
        if va_acc > best_val_acc:
            best_val_acc = va_acc
            torch.save(model.state_dict(), ckpt_path)

        print(
            f"epoch {epoch:3d}/{epochs} | lr {scheduler.get_last_lr()[0]:.4f} | "
            f"train loss {tr_loss:.3f} acc {tr_acc:.3f} | "
            f"val loss {va_loss:.3f} acc {va_acc:.3f}"
            f"{'  <- best' if va_acc == best_val_acc else ''}"
        )

    print(f"\nbest val accuracy: {best_val_acc:.3f}  (saved to {ckpt_path})")
    return history


if __name__ == "__main__":
    # Smoke test: 1 epoch on a TINY slice, CPU. Just proves the loop runs and
    # the loss is a sane number (~ln(10) = 2.30 at the start).
    from torch.utils.data import DataLoader, Subset
    from model import resnet56
    from data import get_dataloaders

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    train_loader, val_loader, _, _ = get_dataloaders(batch_size=128, num_workers=0)
    tiny_train = DataLoader(
        Subset(train_loader.dataset, list(range(256))), batch_size=128
    )
    tiny_val = DataLoader(Subset(val_loader.dataset, list(range(256))), batch_size=128)

    net = resnet56(mode="residual")
    fit(net, tiny_train, tiny_val, device, epochs=1, ckpt_path="smoke_model.pt")
    print("OK: training loop runs.")
