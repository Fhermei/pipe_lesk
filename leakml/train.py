"""Step B: train all models from the training pack, evaluate them and draw the figures.

    python -m leakml.train --pack pack --out outputs
"""
import argparse
import json
import time
import wave
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             roc_auc_score, roc_curve)

from .core import (FUSION_TASKS, TASKS, Bundle, UNet, build_net, export_forest, features, forest_proba,
                   fuse, leak_probability, net_input, spectrogram)

SEED = 42
from .style import BERRY, CMAP, COLOURS, GREY, PURPLE

MAX_EPOCHS, MIN_EPOCHS, PATIENCE = 100, 100, 20
plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 300, "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25,
                     "axes.titleweight": "bold", "axes.prop_cycle": matplotlib.cycler(color=COLOURS)})


def nice(c):
    return c.replace("_", " ")


def save_fig(fig, path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def score(truth, pred, classes):
    present = np.unique(truth)
    return dict(n=int(len(truth)), classes_in_split=int(len(present)),
                accuracy=round(float(accuracy_score(truth, pred)), 4),
                balanced_accuracy=round(float(balanced_accuracy_score(truth, pred)), 4)
                if len(present) > 1 else None,
                macro_f1=round(float(f1_score(truth, pred, average="macro", zero_division=0)), 4))


def plot_confusion(truth, pred, classes, title, path):
    cm = confusion_matrix(truth, pred, labels=range(len(classes)))
    share = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    size = max(4, .55 * len(classes) + 2)
    fig, ax = plt.subplots(figsize=(size + .8, size))
    im = ax.imshow(share, cmap=CMAP, vmin=0, vmax=1)
    ax.grid(False)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if share[i, j] > .5 else "black",
                    fontsize=8)
    ax.set_xticks(range(len(classes)), [nice(c) for c in classes], rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), [nice(c) for c in classes])
    ax.set(xlabel="Predicted", ylabel="True", title=title)
    fig.colorbar(im, ax=ax, fraction=.046, label="share of true class")
    save_fig(fig, path)


def by_recording(prob, y, rec):
    """One decision per recording (average over its windows). Tables keep one decision per row."""
    names = np.unique(rec)
    if len(names) <= 1:
        return prob, y
    return (np.stack([prob[rec == r].mean(0) for r in names]),
            np.array([y[rec == r][0] for r in names]))


def augment(w, rng):
    """Add noise at 5 to 30 dB signal-to-noise ratio (training data only)."""
    snr = rng.uniform(5, 30, size=(len(w),) + (1,) * (w.ndim - 1))
    power = ((w - w.mean(-1, keepdims=True)) ** 2).mean(-1, keepdims=True)
    return (w + rng.standard_normal(w.shape) * np.sqrt(power / 10 ** (snr / 10))).astype(np.float32)


def train_cnn(kind, Xtr, ytr, Xva, yva, n_classes, device, epochs, log):
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    sample = Xtr[rng.choice(len(Xtr), min(len(Xtr), 1000), replace=False)]
    if kind == "wave":
        mean, std = 0.0, float((sample - sample.mean(-1, keepdims=True)).std() + 1e-12)
    else:
        z = spectrogram(sample) if kind == "spec" else sample / 255.0
        mean, std = float(z.mean()), float(z.std() + 1e-12)
    channels, length = Xtr.shape[1], Xtr.shape[-1]
    net = build_net(kind, channels, n_classes, length).to(device)
    weight = 1 / np.maximum(np.bincount(ytr, minlength=n_classes), 1)
    loss_fn = torch.nn.CrossEntropyLoss(torch.tensor(weight / weight.sum() * n_classes,
                                                     dtype=torch.float32).to(device))
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    val_x = net_input(kind, Xva if len(Xva) else Xtr, mean, std)
    val_y = torch.tensor(yva if len(Xva) else ytr)
    best, best_state, wait, history = 1e9, None, 0, []
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=6)
    cache = None
    if kind == "spec":   # one clean + three noisy copies, prepared once: much faster epochs
        cache = torch.stack([net_input(kind, Xtr, mean, std)]
                            + [net_input(kind, augment(Xtr, rng), mean, std) for _ in range(3)])
    for epoch in range(1, epochs + 1):
        net.train()
        order, total = rng.permutation(len(Xtr)), 0.0
        for i in range(0, len(order), 64):
            idx = order[i:i + 64]
            if len(idx) < 2:
                continue
            if cache is not None:
                x = cache[torch.from_numpy(rng.integers(0, len(cache), len(idx))), torch.from_numpy(idx)]
            else:
                x = net_input(kind, Xtr[idx] if kind == "image" else augment(Xtr[idx], rng), mean, std)
            x, y = x.to(device), torch.tensor(ytr[idx]).to(device)
            opt.zero_grad()
            loss = loss_fn(net(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        net.eval()
        with torch.no_grad():
            out = torch.cat([net(b.to(device)).cpu() for b in val_x.split(256)])
            v_loss = torch.nn.functional.cross_entropy(out, val_y).item()
            v_acc = (out.argmax(1) == val_y).float().mean().item()
        history.append((total / len(Xtr), v_loss, v_acc))
        sched.step(v_loss)
        if epoch == 1 or epoch % 5 == 0:
            log(f"    epoch {epoch:3d}/{epochs}  train loss {total / len(Xtr):.3f}  val loss {v_loss:.3f}  val acc {v_acc:.2f}")
        if epoch >= 5 and v_loss < best - 1e-4:   # the first epochs are still unstable
            best, wait = v_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        elif epoch >= 5:
            wait += 1
            if wait >= PATIENCE and epoch >= MIN_EPOCHS:
                break
    if best_state is None:   # only when fewer than 5 epochs were requested
        best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    kept = int(np.argmin([h[1] for h in history[4:]] or [0])) + 5
    log(f"    CNN ran {epoch} epochs; best model kept from about epoch {min(kept, epoch)}")
    return best_state, mean, std, channels, length, np.array(history)


def train_task(task, pack, out, device, epochs, log):
    spec = TASKS[task]
    kind = spec["kind"]
    d = np.load(pack / f"{task}.npz")
    X, split, rec = d["X"], d["split"], d["rec"]
    classes = sorted(set(d["y"].tolist()))
    y = np.array([classes.index(c) for c in d["y"]])
    tr, va, te = (split == "train"), (split == "val"), (split == "test")
    if len(classes) < 2 or len(np.unique(y[tr])) < len(classes) or not te.any():
        log(f"  SKIPPED {task}: needs at least 2 classes, each with 2 or more separate recordings")
        return None
    log(f"  {task}: train {tr.sum()}, val {va.sum()}, test {te.sum()} windows, {len(classes)} classes")

    def flat(w):
        if kind == "table":
            return w.reshape(len(w), -1)
        if kind == "image":
            return w.reshape(len(w), -1) / 255.0
        return features(w)

    rf = RandomForestClassifier(n_estimators=150, min_samples_leaf=2, class_weight="balanced",
                                random_state=SEED, n_jobs=-1)
    names = np.array(classes, dtype=object)
    rf.fit(flat(X[tr]), names[y[tr]])                 # names, not digits, keeps scikit-learn happy
    order = [list(rf.classes_).index(c) for c in classes]
    rf_path = out / "models" / f"{task}_rf.npz"
    export_forest(rf, rf_path)
    with np.load(rf_path) as z:
        forest = {k: z[k] for k in z.files}
    for k in list(forest):                              # keep the class order of this project
        if k.startswith("v"):
            forest[k] = forest[k][:, order]
    np.savez_compressed(rf_path, **forest)

    state = mean = std = None
    channels = length = 0
    history = None
    if kind != "table":
        state, mean, std, channels, length, history = train_cnn(
            kind, X[tr], y[tr], X[va], y[va], len(classes), device, epochs, log)
    info = dict(task=task, classes=classes, kind=kind, state=state, mean=mean, std=std,
                channels=channels, length=length, best="rf")
    torch.save(info, out / "models" / f"{task}.pt")

    result = dict(title=spec["title"], classes=classes, models={})
    bundle = Bundle(out / "models", task)
    keys = ["rf"] + (["cnn"] if state is not None else [])
    for m in keys:
        result["models"][m] = {}
        for name, mask in (("val", va), ("test", te)):
            if not mask.any():
                continue
            p, t = by_recording(bundle.proba(X[mask], m), y[mask], rec[mask])
            result["models"][m][name] = score(t, p.argmax(1), classes)
    # choose the model on VALIDATION only; the test set plays no part in the choice
    def val_score(m):
        s = result["models"][m].get("val", {})
        return (s.get("macro_f1", 0), m == "rf")
    best = max(keys, key=val_score)
    info["best"] = result["best"] = best
    torch.save(info, out / "models" / f"{task}.pt")

    bundle = Bundle(out / "models", task)
    p, t = by_recording(bundle.proba(X[te]), y[te], rec[te])
    plot_confusion(t, p.argmax(1), classes, f"{spec['title']} (test)", out / "figures" / f"{task}_confusion.png")
    if len(classes) == 2 and len(np.unique(t)) == 2:
        fpr, tpr, _ = roc_curve(t, p[:, 1])
        auc = roc_auc_score(t, p[:, 1])
        fig, ax = plt.subplots(figsize=(4.5, 4))
        ax.plot(fpr, tpr, color=BERRY, lw=1.8, label=f"AUC = {auc:.2f}")
        ax.plot([0, 1], [0, 1], "--", color=GREY)
        ax.set(xlabel="False alarm rate", ylabel="Detection rate", title=f"{spec['title']}: ROC")
        ax.legend(frameon=False)
        save_fig(fig, out / "figures" / f"{task}_roc.png")
    if history is not None:
        fig, (a, b) = plt.subplots(1, 2, figsize=(8, 3.2))
        ep = np.arange(1, len(history) + 1)
        a.plot(ep, history[:, 0], color=BERRY, label="train")
        a.plot(ep, history[:, 1], color=PURPLE, label="validation")
        a.set(xlabel="Epoch", ylabel="Loss", title="Learning curve")
        a.legend(frameon=False)
        b.plot(ep, history[:, 2], color=PURPLE)
        b.set(xlabel="Epoch", ylabel="Accuracy", title="Validation accuracy", ylim=(0, 1.02))
        save_fig(fig, out / "figures" / f"{task}_training.png")
    return result


def run_fusion(pack, out, results, log):
    """Combine the testbed sensors, one decision per test condition."""
    tasks = [t for t in FUSION_TASKS if t in results]
    if len(tasks) < 2:
        log("  fusion: needs at least two trained testbed sensors (skipped)")
        return None
    data = {}
    for t in tasks:
        d = np.load(pack / f"{t}.npz")
        data[t] = (Bundle(out / "models", t), d["X"], d["y"], d["split"], d["group"])
    weights = {t: max(results[t]["models"][results[t]["best"]].get("val", {}).get("macro_f1", .5), .05)
               for t in tasks}
    report = dict(weights=weights, sensors=tasks)
    classes = sorted({c for t in tasks for c in results[t]["classes"]})
    for split_name in ("val", "test"):
        cache, groups = {}, {}
        for t, (b, X, y, split, group) in data.items():
            mask = split == split_name
            if mask.any():
                prob = b.proba(X[mask])
                for g in np.unique(group[mask]):
                    cache.setdefault(g, {})[t] = (b.classes, prob[group[mask] == g].mean(0))
                    groups[g] = str(y[mask][group[mask] == g][0])
        both = [g for g in cache if len(cache[g]) >= 2]
        if not both:
            continue
        truth, pred, vote = [], [], []
        for g in both:
            cl, p = fuse(cache[g], weights)
            truth.append(classes.index(groups[g]))
            pred.append(classes.index(cl[int(p.argmax())]))
            picks = [c[int(q.argmax())] for c, q in cache[g].values()]
            top = [c for c in picks if picks.count(c) == max(map(picks.count, picks))]
            winner = cl[int(p.argmax())] if cl[int(p.argmax())] in top else top[0]   # tie: weighted result
            vote.append(classes.index(winner))
        report[split_name] = score(np.array(truth), np.array(pred), classes)
        report[split_name + "_voting"] = score(np.array(truth), np.array(vote), classes)
        if split_name == "test":
            plot_confusion(truth, pred, classes, "Multimodal fusion (test)", out / "figures" / "fusion_confusion.png")
    return report


def train_satellite(pack, out, device, epochs, log):
    path = pack / "satellite.npz"
    if not path.exists():
        return None
    d = np.load(path)
    X, Y, split = d["X"].astype(np.float32), d["Y"].astype(np.float32), d["split"]
    tr, va, te = split == "train", split == "val", split == "test"
    if tr.sum() < 4 or not te.any() or Y[tr].sum() == 0:
        log("  satellite: not enough image/mask pairs (skipped)")
        return None
    torch.manual_seed(SEED)
    mean = X[tr].mean((0, 2, 3), keepdims=True)
    std = X[tr].std((0, 2, 3), keepdims=True) + 1e-6
    X = (X - mean) / std
    net = UNet(X.shape[1]).to(device)
    pos = float(min((1 - Y[tr].mean()) / (Y[tr].mean() + 1e-6), 50))
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos).to(device))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    rng = np.random.default_rng(SEED)
    check = va if va.any() else tr
    best, best_state, wait = 1e9, None, 0
    for epoch in range(epochs):
        net.train()
        order = np.where(tr)[0][rng.permutation(tr.sum())]
        for i in range(0, len(order), 8):
            x = torch.from_numpy(X[order[i:i + 8]]).to(device)
            y = torch.from_numpy(Y[order[i:i + 8]]).to(device)
            opt.zero_grad()
            loss_fn(net(x), y).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = np.mean([loss_fn(net(torch.from_numpy(X[i:i + 1]).to(device)),
                                 torch.from_numpy(Y[i:i + 1]).to(device)).item() for i in np.where(check)[0]])
        if v < best:
            best, wait = v, 0
            best_state = {k: t.detach().cpu().clone() for k, t in net.state_dict().items()}
        else:
            wait += 1
            if wait >= 15 and epoch >= MIN_EPOCHS - 1:
                break
    net.load_state_dict(best_state)
    net.eval()
    inter = pred_sum = true_sum = 0
    shown = []
    with torch.no_grad():
        for i in np.where(te)[0]:
            p = (torch.sigmoid(net(torch.from_numpy(X[i:i + 1]).to(device)))[0, 0].cpu().numpy() > .5)
            t = Y[i, 0] > .5
            inter += (p & t).sum()
            pred_sum += p.sum()
            true_sum += t.sum()
            if t.any() and len(shown) < 3:
                shown.append((X[i, 0], t, p))
    if shown:
        fig, axes = plt.subplots(len(shown), 3, figsize=(7.5, 2.5 * len(shown)), squeeze=False)
        for row, images in zip(axes, shown):
            for ax, im, title in zip(row, images, ["Image (band 1)", "True mask", "Predicted"]):
                ax.imshow(im, cmap=CMAP)
                ax.set_title(title)
                ax.axis("off")
        save_fig(fig, out / "figures" / "satellite_examples.png")
    torch.save(dict(state=best_state, channels=int(X.shape[1]), mean=torch.from_numpy(mean),
                    std=torch.from_numpy(std)), out / "models" / "satellite_unet.pt")
    return dict(pairs_test=int(te.sum()), iou=round(float(inter / max(pred_sum + true_sum - inter, 1)), 4),
                dice=round(float(2 * inter / max(pred_sum + true_sum, 1)), 4))


def export_samples(pack, out, tasks):
    """Save a few TEST recordings (never used in training) for the dashboard."""
    folder = out / "test_samples"
    folder.mkdir(exist_ok=True)
    for t in tasks:
        d = np.load(pack / f"{t}.npz")
        X, y, rec, split, group = d["X"], d["y"], d["rec"], d["split"], d["group"]
        kind = TASKS[t]["kind"]
        for c in sorted(set(y[split == "test"].tolist())):
            idx = np.where((split == "test") & (y == c))[0]
            idx = idx[rec[idx] == rec[idx[0]]][:5]
            cond = "".join(ch if ch.isalnum() else "-" for ch in str(group[idx[0]]))[:40]
            name = f"{t}__{c}__{cond}"
            if kind == "spec":
                x = X[idx, 0].ravel()
                x = x / max(1.0, float(np.abs(x).max()))
                with wave.open(str(folder / f"{name}.wav"), "wb") as w:
                    w.setnchannels(1)
                    w.setsampwidth(4)
                    w.setframerate(TASKS[t]["fs"])
                    w.writeframes((x.astype(np.float64) * (2 ** 31 - 1)).astype("<i4").tobytes())
            elif kind == "image":
                from PIL import Image
                Image.fromarray(X[idx[0], 0 if X[idx[0]].ndim == 4 else slice(None)]
                                .reshape(3, 64, 64).transpose(1, 2, 0).astype(np.uint8)).save(folder / f"{name}.png")
            else:
                if kind == "table":
                    idx = np.where((split == "test") & (y == c))[0][:20]
                    rows = X[idx].reshape(len(idx), -1)
                    header = {"gas": "mq2,mq3,mq5,mq6,mq7,mq8,mq135",
                              "scada": "pressure,flow_rate,temperature,pump_speed,energy_consumption,valve_status"}[t]
                else:
                    rows = np.concatenate(list(X[idx]), axis=-1).T
                    header = "x,y,z" if rows.shape[1] == 3 else "value"
                np.savetxt(folder / f"{name}.csv", rows, delimiter=",", header=header, comments="", fmt="%.8g")


def overview(results, fusion, out):
    names, vals = [], []
    for t, r in results.items():
        s = r["models"][r["best"]].get("test")
        if s:
            names.append(r["title"])
            vals.append(s["macro_f1"])
    if fusion and "test" in fusion:
        names.append("Multimodal fusion (testbed)")
        vals.append(fusion["test"]["macro_f1"])
    if not names:
        return
    fig, ax = plt.subplots(figsize=(8, .45 * len(names) + 1.2))
    bars = ax.barh(names[::-1], vals[::-1], height=.45, color=[COLOURS[i % 6] for i in range(len(names))])
    ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.set(xlim=(0, 1.1), xlabel="Macro F1 on test data", title="Performance of the best model per data type")
    save_fig(fig, out / "figures" / "overview.png")


def run(pack, out, epochs=MAX_EPOCHS, log=print, only=None):
    """only=None trains everything. only=['accel'] trains just that and keeps the other results."""
    pack, out = Path(pack), Path(out)
    for sub in ("models", "figures"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    np.random.seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"Training on: {device}")
    start, results, old = time.time(), {}, {}
    if only is not None and (out / "models" / "metrics.json").exists():
        old = json.loads((out / "models" / "metrics.json").read_text())
        results = old.get("tasks", {})
    for task in TASKS:
        if (only is None or task in only) and (pack / f"{task}.npz").exists():
            r = train_task(task, pack, out, device, epochs, log)
            if r:
                results[task] = r
    fusion = run_fusion(pack, out, results, log)
    if only is None or "satellite" in only:
        satellite = train_satellite(pack, out, device, epochs, log)
    else:
        satellite = old.get("satellite")
    export_samples(pack, out, results)
    overview(results, fusion, out)
    report = dict(tasks=results, fusion=fusion, satellite=satellite)
    (out / "models" / "metrics.json").write_text(json.dumps(report, indent=1))
    lines = ["task,model,chosen,split,items,accuracy,balanced_accuracy,macro_f1"]
    for t, r in results.items():
        for m, splits in r["models"].items():
            for s, v in splits.items():
                lines.append(f"{t},{m},{m == r['best']},{s},{v['n']},{v['accuracy']},"
                             f"{v['balanced_accuracy']},{v['macro_f1']}")
    for s in ("val", "test"):
        if fusion and s in fusion:
            v = fusion[s]
            lines.append(f"fusion,late,True,{s},{v['n']},{v['accuracy']},{v['balanced_accuracy']},{v['macro_f1']}")
    for s in ("val", "test"):
        if fusion and s + "_voting" in fusion:
            v = fusion[s + "_voting"]
            lines.append(f"fusion,voting,False,{s},{v['n']},{v['accuracy']},{v['balanced_accuracy']},{v['macro_f1']}")
    (out / "results_table.csv").write_text("\n".join(lines))
    log(f"\nFinished in {(time.time() - start) / 60:.1f} minutes. Outputs are in {out}")
    log("\n".join(lines))
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default="pack")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    a = ap.parse_args()
    run(a.pack, a.out, a.epochs)
