"""Experiment 1: Hub metadata, convolution and pooling from scratch, basic CNN."""
import numpy as np
import torch
from torch import nn

import common

DATASET_ID = "uoft-cs/cifar10"
MODEL_ID = "google/vit-base-patch16-224"
SPLIT_SIZES = (10_000, 2_000, 2_000)


def show_hub_metadata():
    from huggingface_hub import dataset_info, model_info

    for kind, lookup, repo in (("dataset", dataset_info, DATASET_ID),
                               ("model", model_info, MODEL_ID)):
        try:
            info = lookup(repo)
        except OSError as error:
            print(f"{kind} {repo}: metadata unavailable ({error})")
            continue
        license_tags = [t for t in info.tags or [] if t.startswith("license:")]
        print(f"{kind} {repo}: downloads={info.downloads} likes={info.likes} {license_tags}")


def output_size(size, kernel, stride, padding):
    return (size + 2 * padding - kernel) // stride + 1


def windows(image, kernel, stride):
    view = np.lib.stride_tricks.sliding_window_view(image, (kernel, kernel))
    return view[::stride, ::stride]


def convolve2d(image, kernel, stride=1, padding=0):
    padded = np.pad(image, padding)
    return (windows(padded, kernel.shape[0], stride) * kernel).sum(axis=(2, 3))


def max_pool2d(image, size=2, stride=2):
    return windows(image, size, stride).max(axis=(2, 3))


def explore_dimensions():
    image = np.random.rand(32, 32)
    print("kernel stride padding -> conv, pooled")
    for kernel in (3, 5, 7):
        for stride in (1, 2):
            for padding in (0, 1):
                result = convolve2d(image, np.ones((kernel, kernel)) / kernel**2,
                                    stride, padding)
                assert result.shape[0] == output_size(32, kernel, stride, padding)
                print(f"{kernel:6} {stride:6} {padding:7} -> "
                      f"{result.shape}, {max_pool2d(result).shape}")


def build_cnn():
    def block(inp, out):
        return nn.Sequential(nn.Conv2d(inp, out, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))

    return nn.Sequential(block(3, 32), block(32, 64), block(64, 128), nn.Flatten(),
                         nn.Linear(128 * 4 * 4, 128), nn.ReLU(), nn.Dropout(0.3),
                         nn.Linear(128, 10))


def plot_predictions(images, truth, predicted, path):
    fig, axes = common.plt.subplots(2, 5, figsize=(11, 5))
    for ax, image, real, guess in zip(axes.flat, images, truth, predicted):
        ax.imshow(image.permute(1, 2, 0).numpy())
        ax.set_title(f"{common.CIFAR_CLASSES[guess]}\n({common.CIFAR_CLASSES[real]})",
                     color="green" if guess == real else "red", fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    common.plt.close(fig)


def main():
    args = common.parse_args(__doc__, epochs=10)
    common.set_seed()
    torch.manual_seed(common.SEED)
    out = common.output_dir("exp1", args.smoke)
    if not args.smoke:
        show_hub_metadata()
    explore_dimensions()

    train, val, test = common.load_cifar10(SPLIT_SIZES, args.smoke)
    model = build_cnn()
    history = common.fit(model, train, val, args.epochs)
    predicted = common.predict(model, test[0])
    print(f"test accuracy {(predicted == test[1]).float().mean():.4f}")

    common.plot_curves({"cnn": history}, out / "learning_curves.png")
    common.plot_confusion(common.confusion_matrix(test[1], predicted, 10),
                          common.CIFAR_CLASSES, out / "confusion_matrix.png")
    plot_predictions(test[0][:10], test[1][:10], predicted[:10], out / "predictions.png")


if __name__ == "__main__":
    main()
