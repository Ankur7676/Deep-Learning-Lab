"""Experiment 2: AG News, mean-embedding baseline vs 1D CNN, and typo robustness."""
import random
import re
from collections import Counter

import torch
from torch import nn

import common

CLASSES = ("World", "Sports", "Business", "Sci/Tech")
PAD, UNKNOWN = 0, 1
VOCAB_SIZE = 20_000
MAX_TOKENS = 64
EMBED_DIM = 100
FILTERS = 100
KERNEL_SIZES = (3, 4, 5)
TYPO_RATE = 0.15
TRAIN_ROWS, VAL_ROWS = 20_000, 2_000


def tokenize(text):
    return re.findall(r"[a-z0-9']+", text.lower())


def add_typos(text, rng, rate=TYPO_RATE):
    """Swap two adjacent letters in a random share of the longer words."""
    words = text.split()
    for i, word in enumerate(words):
        if len(word) > 3 and rng.random() < rate:
            j = rng.randrange(len(word) - 1)
            words[i] = word[:j] + word[j + 1] + word[j] + word[j + 2:]
    return " ".join(words)


def build_vocab(texts):
    counts = Counter(token for text in texts for token in tokenize(text))
    common_words = counts.most_common(VOCAB_SIZE - 2)
    return {word: index for index, (word, _) in enumerate(common_words, start=2)}


def encode(texts, vocab):
    rows = []
    for text in texts:
        ids = [vocab.get(token, UNKNOWN) for token in tokenize(text)][:MAX_TOKENS]
        rows.append(ids + [PAD] * (MAX_TOKENS - len(ids)))
    return torch.tensor(rows)


class MeanBaseline(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, EMBED_DIM, padding_idx=PAD)
        self.head = nn.Linear(EMBED_DIM, len(CLASSES))

    def forward(self, ids):
        mask = (ids != PAD).unsqueeze(-1)
        mean = (self.embed(ids) * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.head(mean)


class TextCNN(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, EMBED_DIM, padding_idx=PAD)
        self.convs = nn.ModuleList(nn.Conv1d(EMBED_DIM, FILTERS, k) for k in KERNEL_SIZES)
        self.dropout = nn.Dropout(0.4)
        self.head = nn.Linear(FILTERS * len(KERNEL_SIZES), len(CLASSES))

    def forward(self, ids):
        x = self.embed(ids).transpose(1, 2)
        pooled = [torch.relu(conv(x)).amax(dim=2) for conv in self.convs]
        return self.head(self.dropout(torch.cat(pooled, dim=1)))


def load_news(smoke):
    """Return (train_texts, train_labels, test_texts, test_labels)."""
    if smoke:
        topics = ("election government minister", "match team player",
                  "market shares profit", "software internet computer")
        labels = [i % 4 for i in range(80)]
        texts = [f"{topics[label]} report number {i}" for i, label in enumerate(labels)]
        return texts, labels, texts[:20], labels[:20]

    from datasets import load_dataset

    try:
        data = load_dataset("fancyzhx/ag_news")
    except (OSError, ValueError) as error:
        raise SystemExit(f"Could not load AG News: {error}") from error
    train = data["train"].shuffle(seed=common.SEED).select(range(TRAIN_ROWS + VAL_ROWS))
    test = data["test"]
    return list(train["text"]), list(train["label"]), list(test["text"]), list(test["label"])


def main():
    args = common.parse_args(__doc__, epochs=5)
    common.set_seed()
    out = common.output_dir("exp2", args.smoke)
    texts, labels, test_texts, test_labels = load_news(args.smoke)
    split = len(texts) - (16 if args.smoke else VAL_ROWS)
    train_texts, val_texts = texts[:split], texts[split:]
    train_y, val_y = torch.tensor(labels[:split]), torch.tensor(labels[split:])
    test_y = torch.tensor(test_labels)

    rng = random.Random(common.SEED)
    clean = train_texts, test_texts
    noisy = ([add_typos(t, rng) for t in train_texts],
             [add_typos(t, rng) for t in test_texts])
    runs = (("baseline", MeanBaseline, clean), ("cnn", TextCNN, clean),
            ("cnn_typos", TextCNN, noisy))

    histories, rows = {}, ["model,test_accuracy"]
    for name, model_class, (fit_texts, eval_texts) in runs:
        print(name)
        torch.manual_seed(common.SEED)
        vocab = build_vocab(fit_texts)
        model = model_class(len(vocab) + 2)
        histories[name] = common.fit(model, (encode(fit_texts, vocab), train_y),
                                     (encode(val_texts, vocab), val_y), args.epochs)
        predicted = common.predict(model, encode(eval_texts, vocab))
        accuracy = (predicted == test_y).float().mean().item()
        print(f"  test accuracy {accuracy:.4f}")
        rows.append(f"{name},{accuracy:.4f}")
        common.plot_confusion(common.confusion_matrix(test_y, predicted, len(CLASSES)),
                              CLASSES, out / f"confusion_{name}.png")

    (out / "test_accuracy.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    common.plot_curves(histories, out / "learning_curves.png")


if __name__ == "__main__":
    main()
