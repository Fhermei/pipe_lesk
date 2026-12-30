"""Leak / no-leak video model. Videos are found in folders named leak and no_leak."""
from pathlib import Path
import cv2
import numpy as np
import torch
from .core import Net2D

EXT = {".mp4", ".avi", ".mov", ".mkv", ".wmv"}


def clips(path, n_clips=30):
    """One motion picture (64 x 64) per short clip: how much each pixel changes."""
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for start in np.linspace(0, max(total - 60, 0), n_clips).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(start))
        frames = []
        for i in range(60):
            ok, f = cap.read()
            if not ok:
                break
            if i % 4 == 0:
                frames.append(cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (64, 64)))
        if len(frames) > 3:
            s = np.stack(frames).astype(np.float32)
            out.append(np.abs(s - np.median(s, 0)).mean(0)[None] / 10)
    cap.release()
    return np.stack(out).astype(np.float32) if out else np.zeros((0, 1, 64, 64), np.float32)


def train(root, out="my_results", epochs=100):
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    data = {"train": [], "val": [], "test": []}
    for label, name in enumerate(["no_leak", "leak"]):
        files = sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in EXT
                       and p.parent.name.lower().replace("-", "_").replace(" ", "_") == name)
        print(name, "videos:", len(files))
        if len(files) < 3:
            raise ValueError(f"Need at least 3 videos in the {name} folder")
        k = max(len(files) // 5, 1)
        files = [files[i] for i in rng.permutation(len(files))]
        for split, part in (("test", files[:k]), ("val", files[k:2 * k]), ("train", files[2 * k:])):
            data[split] += [(clips(f), label) for f in part]
    X, y = {}, {}
    for s, v in data.items():
        X[s] = torch.from_numpy(np.concatenate([c for c, _ in v]))
        y[s] = torch.cat([torch.full((len(c),), l, dtype=torch.long) for c, l in v])
    net = Net2D(1, 2)
    weight = len(y["train"]) / (2 * torch.bincount(y["train"], minlength=2).clamp(min=1).float())
    loss_fn = torch.nn.CrossEntropyLoss(weight)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    best, state = 1e9, None
    for epoch in range(1, epochs + 1):
        net.train()
        for idx in torch.randperm(len(y["train"])).split(32):
            if len(idx) > 1:
                opt.zero_grad()
                loss_fn(net(X["train"][idx]), y["train"][idx]).backward()
                opt.step()
        net.eval()
        with torch.no_grad():
            v = loss_fn(net(X["val"]), y["val"]).item()
        if v < best:
            best, state = v, {k: t.clone() for k, t in net.state_dict().items()}
        if epoch % 10 == 0:
            print(f"epoch {epoch}/{epochs}  val loss {v:.3f}")
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        right = [int(net(torch.from_numpy(c)).softmax(1)[:, 1].mean() >= .5) == l for c, l in data["test"] if len(c)]
    Path(out, "models").mkdir(parents=True, exist_ok=True)
    torch.save(state, Path(out, "models", "video.pt"))
    print(f"Test videos correct: {sum(right)} of {len(right)}")


def predict(path, model):
    net = Net2D(1, 2)
    net.load_state_dict(torch.load(model, map_location="cpu", weights_only=True))
    net.eval()
    x = clips(path)
    if not len(x):
        raise ValueError("Could not read the video")
    with torch.no_grad():
        return net(torch.from_numpy(x)).softmax(1).mean(0).numpy()
