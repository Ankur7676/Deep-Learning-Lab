"""Shared helpers: seeding, plots, CIFAR-10 loading and a classification loop."""
import argparse
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEED = 42
OUTPUT_ROOT = Path("outputs")
CIFAR_CLASSES = ("airplane", "automobile", "bird", "cat", "deer",
                 "dog", "frog", "horse", "ship", "truck")


def parse_args(description, epochs, extra=None):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--epochs", type=int, default=epochs)
    parser.add_argument("--smoke", action="store_true",
                        help="tiny synthetic data, no downloads; checks the code runs")
    if extra:
        extra(parser)
    args = parser.parse_args()
    if args.smoke:
        args.epochs = 1
    return args


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)


def output_dir(name, smoke):
    path = OUTPUT_ROOT / (f"smoke_{name}" if smoke else name)
    path.mkdir(parents=True, exist_ok=True)
    return path


def confusion_matrix(truth, predicted, classes):
    matrix = np.zeros((classes, classes), dtype=int)
    np.add.at(matrix, (np.asarray(truth), np.asarray(predicted)), 1)
    return matrix


def plot_confusion(matrix, names, path):
    fig, ax = plt.subplots(figsize=(7, 6))
    fig.colorbar(ax.imshow(matrix, cmap="Blues"), ax=ax)
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    for (row, col), count in np.ndenumerate(matrix):
        ax.text(col, row, count, ha="center", va="center", fontsize=8,
                color="white" if count > matrix.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_curves(histories, path):
    """histories: {label: {"train_loss": [...], "val_acc": [...]}}"""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key in zip(axes, ("train_loss", "val_acc")):
        for label, history in histories.items():
            ax.plot(range(1, len(history[key]) + 1), history[key], marker="o", label=label)
        ax.set_title(key)
        ax.set_xlabel("epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def load_cifar10(sizes, smoke):
    """Return [(images NCHW in [0,1], labels)] for train, val and test."""
    import torch

    if smoke:
        generator = torch.Generator().manual_seed(SEED)
        return [(torch.rand(n, 3, 32, 32, generator=generator),
                 torch.randint(0, 10, (n,), generator=generator)) for n in (64, 32, 32)]

    from datasets import load_dataset

    try:
        data = load_dataset("uoft-cs/cifar10")
    except (OSError, ValueError) as error:
        raise SystemExit(f"Could not load CIFAR-10: {error}") from error

    def take(split, start, count):
        rows = split.select(range(start, start + count))
        images = np.stack([np.asarray(image) for image in rows["img"]])
        tensor = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255
        return tensor, torch.tensor(rows["label"])

    train = data["train"].shuffle(seed=SEED)
    test = data["test"].shuffle(seed=SEED)
    n_train, n_val, n_test = sizes
    return [take(train, 0, n_train), take(train, n_train, n_val), take(test, 0, n_test)]


def predict(model, inputs, batch_size=256):
    import torch

    model.eval()
    with torch.no_grad():
        return torch.cat([model(batch).argmax(1) for batch in inputs.split(batch_size)])


def fit(model, train, val, epochs, lr=1e-3, batch_size=64, augment=None):
    import torch
    from torch import nn

    torch.manual_seed(SEED)
    inputs, labels = train
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    history = {"train_loss": [], "val_acc": []}
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for index in torch.randperm(len(labels)).split(batch_size):
            batch = augment(inputs[index]) if augment else inputs[index]
            optimizer.zero_grad()
            loss = loss_fn(model(batch), labels[index])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(index)
        accuracy = (predict(model, val[0]) == val[1]).float().mean().item()
        history["train_loss"].append(total / len(labels))
        history["val_acc"].append(accuracy)
        print(f"  epoch {epoch}/{epochs} loss {total / len(labels):.4f} val_acc {accuracy:.4f}")
    return history
