"""Signal processing, models and prediction. Training and the dashboard both use this file,
so data is treated in exactly the same way in both places."""
import io
import wave
from pathlib import Path

import numpy as np
import torch
from torch import nn

# ----------------------------------------------------------------- task definitions
# kind: wave = 1D-CNN on the signal, spec = 2D-CNN on a spectrogram, image = 2D-CNN, table = forest only
TASKS = {
    "accel":      dict(title="Accelerometer (testbed)", kind="wave", win=8192, fs=25600),
    "pressure":   dict(title="Dynamic pressure (testbed)", kind="wave", win=8192, fs=25600),
    "hydrophone": dict(title="Hydrophone (testbed)", kind="spec", win=8000, fs=8000),
    "sound":      dict(title="Pipe sound: leak / no leak", kind="spec", win=4096, fs=4096),
    "mpu":        dict(title="Low-cost 3-axis vibration", kind="wave", win=128, fs=14.3),
    "gpla":       dict(title="GPLA-12 gas pipeline acoustic", kind="wave", win=1460, fs=292),
    "gas":        dict(title="Gas sensors (MQ)", kind="table", win=7, fs=0),
    "scada":      dict(title="SCADA operating events", kind="table", win=6, fs=0),
    "gas_image":  dict(title="Thermal images (gas type)", kind="image", win=64, fs=0),
}
FUSION_TASKS = ["accel", "pressure", "hydrophone"]
MQ = ["mq2", "mq3", "mq5", "mq6", "mq7", "mq8", "mq135"]
SCADA = ["pressure", "flow_rate", "temperature", "pump_speed", "energy_consumption", "valve_status"]


# ----------------------------------------------------------------- signal processing
def resample(x, fs, new_fs):
    """FFT resampling along the last axis."""
    if not fs or not new_fs or abs(fs - new_fs) < 1e-6:
        return x
    n = x.shape[-1]
    m = max(int(round(n * new_fs / fs)), 2)
    spec = np.fft.rfft(x, axis=-1)
    out = np.zeros(x.shape[:-1] + (m // 2 + 1,), dtype=complex)
    k = min(out.shape[-1], spec.shape[-1])
    out[..., :k] = spec[..., :k]
    return np.fft.irfft(out, m, axis=-1) * (m / n)


def windows(x, win, max_windows=None):
    """Cut a signal (length,) or (channels, length) into equal windows, spread over the recording."""
    x = np.atleast_2d(np.asarray(x, dtype=np.float32))
    n = x.shape[-1]
    if n == 0:
        return np.zeros((0, x.shape[0], win), np.float32)
    if n < win:                                      # short recording: repeat it to fill one window
        x = np.tile(x, (1, int(np.ceil(win / n))))[:, :win]
        n = win
    starts = np.arange(0, n - win + 1, win)
    if max_windows and len(starts) > max_windows:
        starts = starts[np.linspace(0, len(starts) - 1, max_windows).astype(int)]
    return np.stack([x[:, s:s + win] for s in starts]).astype(np.float32)


def features(w):
    """Hand-made features for the Random Forest. w has shape (windows, channels, length)."""
    w = w - w.mean(-1, keepdims=True)
    std = w.std(-1) + 1e-12
    rms = np.sqrt((w ** 2).mean(-1))
    peak = np.abs(w).max(-1)
    z = w / std[..., None]
    spec = np.abs(np.fft.rfft(w * np.hanning(w.shape[-1]), axis=-1)) ** 2
    p = spec / (spec.sum(-1, keepdims=True) + 1e-20)
    f = np.linspace(0, 0.5, p.shape[-1])
    centre = (p * f).sum(-1)
    spread = np.sqrt((p * (f - centre[..., None]) ** 2).sum(-1))
    entropy = -(p * np.log(p + 1e-20)).sum(-1) / np.log(p.shape[-1])
    zero = (np.diff(np.signbit(w).astype(np.int8), axis=-1) != 0).mean(-1)
    bands = [b.sum(-1) for b in np.array_split(p, 16, axis=-1)]
    cols = [np.log10(rms + 1e-12), np.log10(peak + 1e-12), peak / (rms + 1e-12), (z ** 3).mean(-1),
            (z ** 4).mean(-1), zero, centre, spread, entropy] + bands
    return np.nan_to_num(np.stack(cols, -1).reshape(len(w), -1)).astype(np.float32)


def spectrogram(w, size=64):
    """Log spectrogram pooled to size x size. w: (windows, 1, length) -> (windows, 1, size, size)."""
    x = w[:, 0]
    n_fft = 512
    hop = max((x.shape[-1] - n_fft) // (size - 1), 1)
    frames = np.stack([x[:, i * hop:i * hop + n_fft] for i in range(size)], 1)
    s = np.log(np.abs(np.fft.rfft(frames * np.hanning(n_fft), axis=-1)) ** 2 + 1e-10)[..., 1:]   # 256 bins
    s = s.reshape(len(x), size, size, -1).mean(-1)
    return s.transpose(0, 2, 1)[:, None].astype(np.float32)


# ----------------------------------------------------------------- neural networks (small and fast)
def _block1d(a, b, k, stride):
    return nn.Sequential(nn.Conv1d(a, b, k, stride, k // 2), nn.BatchNorm1d(b), nn.ReLU(), nn.MaxPool1d(2))


class Net1D(nn.Module):
    def __init__(self, channels, classes, length):
        super().__init__()
        stride = 4 if length > 4000 else 1
        self.body = nn.Sequential(_block1d(channels, 16, 31 if length > 4000 else 7, stride),
                                  _block1d(16, 32, 9, 1), _block1d(32, 64, 5, 1))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(64 * 8, classes))
        self.pool = nn.AdaptiveAvgPool1d(8)

    def forward(self, x):
        return self.head(self.pool(self.body(x)))


class Net2D(nn.Module):
    def __init__(self, channels, classes):
        super().__init__()
        layers, a = [], channels
        for b in (16, 32, 64):
            layers += [nn.Conv2d(a, b, 3, 1, 1), nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d(2)]
            a = b
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(4), nn.Flatten(), nn.Dropout(0.3),
                                  nn.Linear(64 * 16, classes))

    def forward(self, x):
        return self.head(self.body(x))


class UNet(nn.Module):
    """Small U-Net for the satellite masks."""
    def __init__(self, channels):
        super().__init__()
        def block(a, b):
            return nn.Sequential(nn.Conv2d(a, b, 3, 1, 1), nn.BatchNorm2d(b), nn.ReLU(),
                                 nn.Conv2d(b, b, 3, 1, 1), nn.BatchNorm2d(b), nn.ReLU())
        self.d1, self.d2, self.d3 = block(channels, 16), block(16, 32), block(32, 64)
        self.u2, self.c2 = nn.ConvTranspose2d(64, 32, 2, 2), block(64, 32)
        self.u1, self.c1 = nn.ConvTranspose2d(32, 16, 2, 2), block(32, 16)
        self.out = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        a = self.d1(x)
        b = self.d2(nn.functional.max_pool2d(a, 2))
        c = self.d3(nn.functional.max_pool2d(b, 2))
        b = self.c2(torch.cat([self.u2(c), b], 1))
        a = self.c1(torch.cat([self.u1(b), a], 1))
        return self.out(a)


def build_net(kind, channels, classes, length):
    return Net1D(channels, classes, length) if kind == "wave" else Net2D(channels, classes)


def net_input(kind, w, mean, std):
    """Turn raw windows into what the network expects (scaled with TRAINING statistics)."""
    if kind == "wave":
        x = (w - w.mean(-1, keepdims=True) - 0.0) / std
    elif kind == "spec":
        x = (spectrogram(w) - mean) / std
    else:
        x = (w / 255.0 - mean) / std
    return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))


# ----------------------------------------------------------------- forest saved as plain arrays
# (works on any computer, no scikit-learn version problems)
def export_forest(model, path):
    out = {"n": np.array(len(model.estimators_))}
    for i, est in enumerate(model.estimators_):
        t = est.tree_
        v = t.value[:, 0, :]
        out[f"l{i}"], out[f"r{i}"] = t.children_left.astype(np.int32), t.children_right.astype(np.int32)
        out[f"f{i}"], out[f"t{i}"] = t.feature.astype(np.int32), t.threshold.astype(np.float64)
        out[f"v{i}"] = (v / v.sum(1, keepdims=True)).astype(np.float32)
    np.savez_compressed(path, **out)


def forest_proba(forest, X):
    X = np.asarray(X, dtype=np.float32)
    total = 0
    for i in range(int(forest["n"])):
        left, right, feat, thr = forest[f"l{i}"], forest[f"r{i}"], forest[f"f{i}"], forest[f"t{i}"]
        node = np.zeros(len(X), dtype=np.int64)
        while True:
            inner = left[node] >= 0
            if not inner.any():
                break
            idx = np.where(inner)[0]
            n = node[idx]
            node[idx] = np.where(X[idx, feat[n]] <= thr[n], left[n], right[n])
        total = total + forest[f"v{i}"][node]
    return total / int(forest["n"])


# ----------------------------------------------------------------- loading trained models
class Bundle:
    def __init__(self, folder, task):
        folder = Path(folder)
        info = torch.load(folder / f"{task}.pt", map_location="cpu", weights_only=True)
        self.task, self.classes, self.kind = task, info["classes"], info["kind"]
        self.best, self.info = info["best"], info
        self.net = None
        if info["state"] is not None:
            self.net = build_net(self.kind, info["channels"], len(self.classes), info["length"])
            self.net.load_state_dict(info["state"])
            self.net.eval()
        with np.load(folder / f"{task}_rf.npz") as z:
            self.forest = {k: z[k] for k in z.files}

    def proba(self, w, model=None):
        """Class probabilities for each window. w: raw windows."""
        model = model or self.best
        if model == "cnn" and self.net is not None:
            with torch.no_grad():
                x = net_input(self.kind, w, self.info["mean"], self.info["std"])
                return torch.softmax(torch.cat([self.net(b) for b in x.split(256)]), 1).numpy()
        X = w.reshape(len(w), -1) if self.kind in ("table", "image") else features(w)
        if self.kind == "image":
            X = X / 255.0
        return forest_proba(self.forest, X)


def available(folder):
    return [t for t in TASKS if (Path(folder) / f"{t}.pt").exists()]


def leak_probability(classes, p):
    """One 'is there a leak?' number from the class probabilities."""
    if "no_leak" in classes:
        return float(1 - p[classes.index("no_leak")])
    if "leak" in classes:
        return float(p[classes.index("leak")])
    return None


def fuse(results, weights):
    """Late fusion: weighted average of the class probabilities of several sensors.
    results: {task: (classes, probability vector)}"""
    classes = sorted({c for cl, _ in results.values() for c in cl})
    total, w_sum = np.zeros(len(classes)), 0.0
    for task, (cl, p) in results.items():
        w = weights.get(task, 1.0)
        for c, value in zip(cl, p):
            total[classes.index(c)] += w * value
        w_sum += w
    return classes, total / max(w_sum, 1e-9)


# ----------------------------------------------------------------- reading uploaded files
def read_wav(data, raw=False):
    """data: path or bytes. Returns (signal, sampling_rate)."""
    if isinstance(data, (str, Path)):
        raw = str(data).lower().endswith(".raw")
        data = Path(data).read_bytes()
    if raw:
        return np.frombuffer(data[:len(data) // 4 * 4], "<i4").astype(np.float32) / 2 ** 31, 8000
    with wave.open(io.BytesIO(data), "rb") as w:
        fs, width, ch = w.getframerate(), w.getsampwidth(), w.getnchannels()
        buf = w.readframes(w.getnframes())
    if width == 1:
        x = (np.frombuffer(buf, np.uint8).astype(np.float32) - 128) / 128
    elif width == 3:
        b = np.frombuffer(buf, np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        x = np.where(v >= 1 << 23, v - (1 << 24), v).astype(np.float32) / (1 << 23)
    else:
        x = np.frombuffer(buf, f"<i{width}").astype(np.float32) / float(1 << (8 * width - 1))
    return (x.reshape(-1, ch).mean(1) if ch > 1 else x), fs
