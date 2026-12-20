"""Reproduce the UCI Optdigits translation experiment with NumPy."""
import argparse
import csv
import hashlib
import io
import json
import os
import platform
import time
import urllib.request
import zipfile
from pathlib import Path

# Set the thread count before loading NumPy and its BLAS library.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parent
UCI = "https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip"
SEEDS = (17, 29, 43)
EPOCHS = 28
BATCH = 64
RATE = 0.003
DIRECTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))
VIEWS = ((0, 0),) + DIRECTIONS + tuple((2 * y, 2 * x) for y, x in DIRECTIONS)
VIEW_NAMES = ("clean", "up1", "down1", "left1", "right1", "up2", "down2", "left2", "right2")
GROUPS = {"clean": (0,), "shift1": tuple(range(1, 5)), "shift2": tuple(range(5, 9))}
EXPERIMENTS = {"MLP": ("mlp", False), "MLP-aug": ("mlp", True),
               "CNN": ("cnn", False), "CNN-aug": ("cnn", True)}


def load_data(folder):
    names = ("optdigits.tra", "optdigits.tes")
    folder.mkdir(parents=True, exist_ok=True)
    if any(not (folder / name).is_file() for name in names):
        with urllib.request.urlopen(UCI, timeout=45) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
            for name in names:
                (folder / name).write_bytes(archive.read(name))
    datasets, hashes = [], {}
    for name, size in zip(names, (3823, 1797)):
        raw = (folder / name).read_bytes()
        hashes[name] = hashlib.sha256(raw).hexdigest()
        matrix = np.loadtxt(io.BytesIO(raw), delimiter=",", dtype=np.int16)
        if matrix.shape != (size, 65):
            raise ValueError(f"Unexpected shape for {name}: {matrix.shape}")
        pixels, labels = matrix[:, :64], matrix[:, 64]
        if pixels.min() < 0 or pixels.max() > 16 or set(labels) != set(range(10)):
            raise ValueError(f"Invalid pixel or label range in {name}")
        datasets.append((pixels.reshape(-1, 8, 8).astype(np.float32) / 16, labels))
    return datasets, hashes


def translate(images, dy, dx):
    """Move along rows and columns, introducing a zero border and clipping the far edge."""
    output = np.zeros_like(images)
    output[:, max(0, dy):min(8, 8 + dy), max(0, dx):min(8, 8 + dx)] = (
        images[:, max(0, -dy):min(8, 8 - dy), max(0, -dx):min(8, 8 - dx)]
    )
    return output


def weights(rng, fan_in, fan_out, dtype):
    return (rng.standard_normal((fan_in, fan_out)) * np.sqrt(2 / fan_in)).astype(dtype)


class Classifier:
    def __init__(self, architecture, seed, dtype=np.float32):
        self.convolution = architecture == "cnn"
        rng = np.random.default_rng(seed)
        fan_in, hidden = (192, 12) if self.convolution else (64, 34)
        self.params = {
            "W1": weights(rng, fan_in, hidden, dtype),
            "b1": np.zeros(hidden, dtype=dtype),
            "W2": weights(rng, hidden, 10, dtype),
            "b2": np.zeros(10, dtype=dtype),
        }
        if self.convolution:
            self.params.update(K=weights(rng, 9, 12, dtype), c=np.zeros(12, dtype=dtype))

    def forward(self, images):
        p = self.params
        patches, conv = None, None
        if self.convolution:
            padded = np.pad(images, ((0, 0), (1, 1), (1, 1)))
            patches = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(1, 2))
            patches = patches.reshape(-1, 9)
            conv = (patches @ p["K"] + p["c"]).reshape(-1, 8, 8, 12)
            pooled = np.maximum(conv, 0).reshape(-1, 4, 2, 4, 2, 12).mean(axis=(2, 4))
            features = pooled.reshape(-1, 192)
        else:
            features = images.reshape(-1, 64)
        hidden = np.maximum(features @ p["W1"] + p["b1"], 0)
        logits = hidden @ p["W2"] + p["b2"]
        return logits, (features, hidden, patches, conv)

    def loss_and_grad(self, images, labels):
        p = self.params
        logits, (features, hidden, patches, conv) = self.forward(images)
        logits -= logits.max(axis=1, keepdims=True)
        probabilities = np.exp(logits)
        normalizer = probabilities.sum(axis=1, keepdims=True)
        rows = np.arange(len(labels))
        loss = np.mean(np.log(normalizer[:, 0]) - logits[rows, labels])
        probabilities /= normalizer
        probabilities[rows, labels] -= 1
        d_logits = probabilities / len(labels)
        d_hidden = (d_logits @ p["W2"].T) * (hidden > 0)
        grads = {"W2": hidden.T @ d_logits, "b2": d_logits.sum(axis=0),
                 "W1": features.T @ d_hidden, "b1": d_hidden.sum(axis=0)}
        if self.convolution:
            d_pool = (d_hidden @ p["W1"].T).reshape(-1, 4, 4, 12)
            d_conv = d_pool.repeat(2, axis=1).repeat(2, axis=2) / 4
            d_conv = (d_conv * (conv > 0)).reshape(-1, 12)
            grads.update(K=patches.T @ d_conv, c=d_conv.sum(axis=0))
        return float(loss), grads

    def predict(self, images):
        return np.concatenate([
            self.forward(images[start:start + 256])[0].argmax(axis=1)
            for start in range(0, len(images), 256)
        ])


class Adam:
    def __init__(self, params):
        self.params = params
        self.first = {key: np.zeros_like(value) for key, value in params.items()}
        self.second = {key: np.zeros_like(value) for key, value in params.items()}
        self.step = 0

    def update(self, grads):
        self.step += 1
        for key, value in self.params.items():
            grad = grads[key]
            first, second = self.first[key], self.second[key]
            first *= 0.9
            first += 0.1 * grad
            second *= 0.999
            second += 0.001 * grad ** 2
            mean = first / (1 - 0.9 ** self.step)
            variance = second / (1 - 0.999 ** self.step)
            value -= RATE * mean / (np.sqrt(variance) + 1e-8)


def self_check():
    image = np.zeros((1, 8, 8))
    image[0, 0, 0], image[0, 7, 7] = 1, 2
    moved = translate(image, 1, 1)
    assert moved[0, 1, 1] == 1 and moved.sum() == 1
    moved = translate(image, -2, -2)
    assert moved[0, 5, 5] == 2 and moved.sum() == 2
    rng = np.random.default_rng(73)
    images, labels = rng.random((5, 8, 8)), np.arange(5)
    max_error = 0
    for architecture in ("mlp", "cnn"):
        model = Classifier(architecture, 41, np.float64)
        # Positive offsets keep the central-difference probes away from ReLU kinks.
        for key in ("b1", "c"):
            if key in model.params:
                model.params[key][:] = 0.07
        _, grads = model.loss_and_grad(images, labels)
        for key, param in model.params.items():
            for index in rng.choice(param.size, min(param.size, 5), replace=False):
                original = param.flat[index]
                param.flat[index] = original + 1e-6
                plus = model.loss_and_grad(images, labels)[0]
                param.flat[index] = original - 1e-6
                minus = model.loss_and_grad(images, labels)[0]
                param.flat[index] = original
                estimate = (plus - minus) / 2e-6
                max_error = max(max_error, abs(estimate - grads[key].flat[index]))
    assert max_error < 1e-6, max_error
    return max_error


def train(kind, augmented, seed, images, labels):
    model = Classifier(kind, seed)
    optimizer = Adam(model.params)
    sampler = np.random.default_rng(seed + 1000)
    augmentation = np.random.default_rng(seed + 2000)
    history = []
    start = time.perf_counter()
    for _ in range(EPOCHS):
        total_loss = 0
        order = sampler.permutation(len(labels))
        for first in range(0, len(labels), BATCH):
            indices = order[first:first + BATCH]
            batch = images[indices]
            if augmented:
                # 50% original, and 12.5% for each of four one-pixel directions.
                choices = augmentation.integers(0, 8, size=len(indices))
                for direction_id, (dy, dx) in enumerate(DIRECTIONS, start=4):
                    selected = choices == direction_id
                    batch[selected] = translate(batch[selected], dy, dx)
            loss, grads = model.loss_and_grad(batch, labels[indices])
            optimizer.update(grads)
            total_loss += loss * len(indices)
        history.append(total_loss / len(labels))
    return model, history, time.perf_counter() - start


def bootstrap_gain(per_image, seed):
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(per_image), size=(4000, len(per_image)), dtype=np.int32)
    means = per_image[samples].mean(axis=1) * 100
    return np.quantile(means, [0.025, 0.975]).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    gradient_error = self_check()
    print(f"Checks passed. Largest gradient error: {gradient_error:.2e}", flush=True)
    if args.check_only:
        return
    ((train_x, train_y), (test_x, test_y)), hashes = load_data(args.data_dir)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    test_views = [translate(test_x, dy, dx) for dy, dx in VIEWS]
    result, predictions, rows = {}, {}, []
    for name, (kind, augmented) in EXPERIMENTS.items():
        runs, histories, timings = [], [], []
        for seed in SEEDS:
            model, history, seconds = train(kind, augmented, seed, train_x, train_y)
            prediction = np.stack([model.predict(view) for view in test_views])
            rows.append([name, seed, *np.round((prediction == test_y).mean(axis=1) * 100, 6),
                         round(seconds, 4)])
            runs.append(prediction)
            histories.append(history)
            timings.append(seconds)
            print(f"{name:8} seed={seed}: {seconds:.2f}s "
                  f"clean={(prediction[0] == test_y).mean():.4f}", flush=True)
        predictions[name] = np.stack(runs)
        correct = predictions[name] == test_y
        groups = {}
        for group, indices in GROUPS.items():
            scores = correct[:, indices, :].mean(axis=(1, 2)) * 100
            groups[group] = {"mean": float(scores.mean()), "sd": float(scores.std(ddof=1)),
                             "seeds": scores.tolist()}
        result[name] = {
            "groups": groups, "directions": (correct.mean(axis=(0, 2)) * 100).tolist(),
            "history": histories, "seconds": timings,
            "parameters": sum(value.size for value in model.params.values()),
        }
    gains = {}
    for base in ("MLP", "CNN"):
        diff = (predictions[base + "-aug"] == test_y).astype(np.int8) - (predictions[base] == test_y)
        gains[base] = {}
        for name, indices in GROUPS.items():
            per_image = diff[:, indices, :].mean(axis=(0, 1))
            gains[base][name] = {"mean": float(per_image.mean() * 100),
                                 "ci": bootstrap_gain(per_image, 531)}
    with (output / "runs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "seed", *VIEW_NAMES, "training_seconds"])
        writer.writerows(rows)
    np.savez_compressed(output / "predictions.npz", labels=test_y, **predictions)
    metadata = {
        "source": UCI, "sha256": hashes, "python": platform.python_version(),
        "numpy": np.__version__, "os": platform.system(), "os_release": platform.release(),
        "cpu": platform.processor(), "seeds": SEEDS, "epochs": EPOCHS, "batch": BATCH, "lr": RATE,
        "gradient_check_max_abs_error": gradient_error,
        "train_counts": np.bincount(train_y).tolist(), "test_counts": np.bincount(test_y).tolist(),
        "models": result, "gains": gains,
    }
    (output / "metrics.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

