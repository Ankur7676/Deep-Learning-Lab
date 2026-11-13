"""Experiment 4: NumPy RNN with backpropagation through time on spoken digits."""
import wave
from pathlib import Path

import numpy as np

import common

N_MELS, N_MFCC, FRAMES = 26, 13, 32
FRAME_SECONDS, HOP_SECONDS = 0.025, 0.010
N_FFT = 512
HIDDEN, CLASSES = 64, 10
CLIP_NORM = 5.0
BATCH = 32
TEST_INDEXES = range(5)  # the dataset's official split: takes 0-4 are test data


def read_wav(path):
    with wave.open(str(path), "rb") as handle:
        if handle.getsampwidth() != 2 or handle.getnchannels() != 1:
            raise ValueError(f"{path}: expected 16-bit mono audio")
        rate = handle.getframerate()
        samples = np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2")
    return samples / 32768.0, rate


def mel_filters(rate):
    top = 2595 * np.log10(1 + (rate / 2) / 700)
    hertz = 700 * (10 ** (np.linspace(0, top, N_MELS + 2) / 2595) - 1)
    bins = np.fft.rfftfreq(N_FFT, 1 / rate)
    left, centre, right = hertz[:-2, None], hertz[1:-1, None], hertz[2:, None]
    rising = (bins - left) / (centre - left)
    falling = (right - bins) / (right - centre)
    return np.clip(np.minimum(rising, falling), 0, None)


def mfcc(signal, rate):
    length, hop = int(rate * FRAME_SECONDS), int(rate * HOP_SECONDS)
    signal = np.append(signal[:1], signal[1:] - 0.97 * signal[:-1])
    signal = np.pad(signal, (0, max(0, length - len(signal))))
    frames = np.lib.stride_tricks.sliding_window_view(signal, length)[::hop]
    power = np.abs(np.fft.rfft(frames * np.hamming(length), N_FFT)) ** 2 / N_FFT
    log_mel = np.log(power @ mel_filters(rate).T + 1e-10)
    angle = np.pi * np.arange(N_MFCC)[:, None] * (np.arange(N_MELS) + 0.5) / N_MELS
    features = log_mel @ np.cos(angle).T
    features = (features - features.mean(0)) / (features.std(0) + 1e-8)
    picks = np.linspace(0, len(features) - 1, FRAMES).round().astype(int)
    return features[picks]


def load_digits(data_dir):
    files = sorted(Path(data_dir).glob("*.wav"))
    if not files:
        raise SystemExit(f"No .wav files in {data_dir}. Clone "
                         "https://github.com/Jakobovski/free-spoken-digit-dataset "
                         "and pass --data-dir <clone>/recordings")
    parts = {True: ([], []), False: ([], [])}
    for path in files:
        digit, _speaker, index = path.stem.split("_")
        features, labels = parts[int(index) in TEST_INDEXES]
        features.append(mfcc(*read_wav(path)))
        labels.append(int(digit))
    return [(np.stack(x), np.array(y)) for x, y in (parts[False], parts[True])]


def synthetic_digits(rng):
    def make(count):
        labels = rng.integers(0, CLASSES, count)
        features = rng.normal(0, 0.3, (count, FRAMES, N_MFCC))
        features[np.arange(count), :, labels] += 1.5
        return features, labels

    return [make(200), make(50)]


def init_params(rng, inputs, hidden, classes):
    return {
        "Wxh": rng.normal(0, 1 / np.sqrt(inputs), (inputs, hidden)),
        "Whh": np.linalg.qr(rng.normal(size=(hidden, hidden)))[0],
        "Why": rng.normal(0, 1 / np.sqrt(hidden), (hidden, classes)),
        "bh": np.zeros(hidden),
        "by": np.zeros(classes),
    }


def forward(params, batch):
    states = np.zeros((batch.shape[1] + 1, batch.shape[0], params["Whh"].shape[0]))
    for t in range(batch.shape[1]):
        states[t + 1] = np.tanh(batch[:, t] @ params["Wxh"]
                                + states[t] @ params["Whh"] + params["bh"])
    logits = states[-1] @ params["Why"] + params["by"]
    logits -= logits.max(1, keepdims=True)
    probabilities = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    return states, probabilities


def loss_and_gradients(params, batch, labels):
    states, probabilities = forward(params, batch)
    rows = np.arange(len(labels))
    loss = -np.log(probabilities[rows, labels] + 1e-12).mean()
    delta = probabilities.copy()
    delta[rows, labels] -= 1
    delta /= len(labels)

    grads = {name: np.zeros_like(value) for name, value in params.items()}
    grads["Why"] = states[-1].T @ delta
    grads["by"] = delta.sum(0)
    upstream = delta @ params["Why"].T
    for t in reversed(range(batch.shape[1])):
        local = upstream * (1 - states[t + 1] ** 2)
        grads["Wxh"] += batch[:, t].T @ local
        grads["Whh"] += states[t].T @ local
        grads["bh"] += local.sum(0)
        upstream = local @ params["Whh"].T
    return loss, grads


def gradient_check(rng, epsilon=1e-5):
    """Largest relative error between analytic and central-difference gradients."""
    params = init_params(rng, 4, 5, 3)
    batch, labels = rng.normal(size=(2, 6, 4)), np.array([0, 2])
    _, grads = loss_and_gradients(params, batch, labels)
    worst = 0.0
    for name, values in params.items():
        for index in np.ndindex(values.shape):
            original = values[index]
            values[index] = original + epsilon
            plus = loss_and_gradients(params, batch, labels)[0]
            values[index] = original - epsilon
            minus = loss_and_gradients(params, batch, labels)[0]
            values[index] = original
            numeric = (plus - minus) / (2 * epsilon)
            analytic = grads[name][index]
            scale = max(abs(numeric) + abs(analytic), 1e-8)
            worst = max(worst, abs(numeric - analytic) / scale)
    return worst


def train_rnn(params, data, epochs, rng, lr=3e-3):
    features, labels = data
    moment = {k: np.zeros_like(v) for k, v in params.items()}
    velocity = {k: np.zeros_like(v) for k, v in params.items()}
    step = 0
    for epoch in range(1, epochs + 1):
        total = 0.0
        order = rng.permutation(len(labels))
        for start in range(0, len(order), BATCH):
            index = order[start:start + BATCH]
            loss, grads = loss_and_gradients(params, features[index], labels[index])
            total += loss * len(index)
            norm = np.sqrt(sum((g ** 2).sum() for g in grads.values()))
            clip = min(1.0, CLIP_NORM / (norm + 1e-8))
            step += 1
            for name, grad in grads.items():  # Adam
                grad = grad * clip
                moment[name] = 0.9 * moment[name] + 0.1 * grad
                velocity[name] = 0.999 * velocity[name] + 0.001 * grad ** 2
                m_hat = moment[name] / (1 - 0.9 ** step)
                v_hat = velocity[name] / (1 - 0.999 ** step)
                params[name] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        print(f"  epoch {epoch}/{epochs} loss {total / len(labels):.4f}")


def add_data_dir(parser):
    parser.add_argument("--data-dir", default="data/recordings",
                        help="folder of <digit>_<speaker>_<index>.wav files")


def main():
    args = common.parse_args(__doc__, epochs=40, extra=add_data_dir)
    common.set_seed()
    rng = np.random.default_rng(common.SEED)
    out = common.output_dir("exp4", args.smoke)

    error = gradient_check(rng)
    print(f"gradient check: max relative error {error:.2e}")
    (out / "gradient_check.txt").write_text(f"{error:.6e}\n", encoding="utf-8")
    if error > 1e-4:
        raise SystemExit("Gradient check failed; not training.")

    train, test = synthetic_digits(rng) if args.smoke else load_digits(args.data_dir)
    params = init_params(rng, N_MFCC, HIDDEN, CLASSES)
    train_rnn(params, train, args.epochs, rng)

    states, probabilities = forward(params, test[0])
    predicted = probabilities.argmax(1)
    print(f"test accuracy {(predicted == test[1]).mean():.4f}")
    names = [str(d) for d in range(CLASSES)]
    common.plot_confusion(common.confusion_matrix(test[1], predicted, CLASSES),
                          names, out / "confusion_matrix.png")
    fig, ax = common.plt.subplots(figsize=(8, 5))
    fig.colorbar(ax.imshow(states[1:, 0].T, aspect="auto", cmap="coolwarm"), ax=ax)
    ax.set_xlabel("time step")
    ax.set_ylabel("hidden unit")
    fig.savefig(out / "hidden_states.png", dpi=130)
    common.plt.close(fig)


if __name__ == "__main__":
    main()
