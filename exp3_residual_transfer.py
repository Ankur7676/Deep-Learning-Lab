"""Experiment 3: plain vs residual CNN, ResNet-18 transfer learning, Grad-CAM."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18

import common

SPLIT_SIZES = (10_000, 2_000, 2_000)
WIDTHS = (32, 64, 128)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
TRANSFER_SIZE = 96


class Block(nn.Module):
    def __init__(self, inp, out, residual):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(inp, out, 3, padding=1, bias=False), nn.BatchNorm2d(out), nn.ReLU(),
            nn.Conv2d(out, out, 3, padding=1, bias=False), nn.BatchNorm2d(out))
        self.residual = residual
        self.shortcut = nn.Identity() if inp == out else nn.Conv2d(inp, out, 1, bias=False)

    def forward(self, x):
        y = self.body(x)
        if self.residual:
            y = y + self.shortcut(x)
        return F.max_pool2d(F.relu(y), 2)


def small_cnn(residual):
    blocks, channels = [], 3
    for width in WIDTHS:
        blocks.append(Block(channels, width, residual))
        channels = width
    return nn.Sequential(*blocks, nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                         nn.Linear(channels, 10))


class Transfer(nn.Module):
    """ResNet-18 with a new head; optionally lets layer4 learn as well."""

    def __init__(self, unfreeze_layer4, pretrained):
        super().__init__()
        try:
            self.net = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        except OSError as error:
            raise SystemExit(f"Could not download ResNet-18 weights: {error}") from error
        self.net.requires_grad_(False)
        if unfreeze_layer4:
            self.net.layer4.requires_grad_(True)
        self.net.fc = nn.Linear(self.net.fc.in_features, 10)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def train(self, mode=True):
        super().train(mode)
        # Frozen batch-norm layers must keep their ImageNet statistics.
        for module in self.net.modules():
            if isinstance(module, nn.BatchNorm2d) and not module.weight.requires_grad:
                module.eval()
        return self

    def forward(self, x):
        x = F.interpolate(x, TRANSFER_SIZE, mode="bilinear", align_corners=False)
        return self.net((x - self.mean) / self.std)


def grad_cam(model, layer, image):
    captured = {}

    def keep(_module, _inputs, output):
        output.retain_grad()
        captured["maps"] = output

    handle = layer.register_forward_hook(keep)
    model.eval()
    try:
        scores = model(image.unsqueeze(0).clone().requires_grad_(True))
        scores[0, scores[0].argmax()].backward()
    finally:
        handle.remove()
    maps = captured["maps"]
    weights = maps.grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * maps).sum(1, keepdim=True))
    cam = F.interpolate(cam, image.shape[1:], mode="bilinear", align_corners=False)[0, 0]
    return (cam / cam.max().clamp(min=1e-8)).detach()


def plot_feature_maps(model, image, path):
    model.eval()
    with torch.no_grad():
        maps = F.relu(model[0].body[0](image.unsqueeze(0)))[0]
    fig, axes = common.plt.subplots(4, 4, figsize=(7, 7))
    for ax, channel in zip(axes.flat, maps):
        ax.imshow(channel.numpy(), cmap="viridis")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    common.plt.close(fig)


def plot_grad_cam(model, images, path):
    fig, axes = common.plt.subplots(2, len(images), figsize=(2.4 * len(images), 5))
    for column, image in enumerate(images):
        picture = image.permute(1, 2, 0).numpy()
        axes[0, column].imshow(picture)
        axes[1, column].imshow(picture)
        axes[1, column].imshow(grad_cam(model, model[2], image).numpy(),
                               cmap="jet", alpha=0.45)
        axes[0, column].axis("off")
        axes[1, column].axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    common.plt.close(fig)


def main():
    args = common.parse_args(__doc__, epochs=8)
    common.set_seed()
    out = common.output_dir("exp3", args.smoke)
    train, val, test = common.load_cifar10(SPLIT_SIZES, args.smoke)

    builders = {
        "plain": lambda: small_cnn(residual=False),
        "residual": lambda: small_cnn(residual=True),
        "resnet18_frozen": lambda: Transfer(False, pretrained=not args.smoke),
        "resnet18_finetune": lambda: Transfer(True, pretrained=not args.smoke),
    }
    models, histories, rows = {}, {}, ["model,test_accuracy,trainable_parameters"]
    for name, build in builders.items():
        print(name)
        torch.manual_seed(common.SEED)
        model = build()
        lr = 1e-4 if name == "resnet18_finetune" else 1e-3
        histories[name] = common.fit(model, train, val, args.epochs, lr=lr)
        accuracy = (common.predict(model, test[0]) == test[1]).float().mean().item()
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  test accuracy {accuracy:.4f}, trainable parameters {trainable:,}")
        rows.append(f"{name},{accuracy:.4f},{trainable}")
        models[name] = model

    (out / "test_accuracy.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    common.plot_curves(histories, out / "comparison.png")
    plot_feature_maps(models["residual"], test[0][0], out / "feature_maps.png")
    plot_grad_cam(models["residual"], test[0][:5], out / "grad_cam.png")


if __name__ == "__main__":
    main()
