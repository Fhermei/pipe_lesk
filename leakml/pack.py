"""Step A: turn the big DATASET_MERGED folder into a small 'training pack' (.npz files).
Runs on your own computer or in Google Colab. It only reads the data.

    python -m leakml.pack --data "C:\\...\\DATASET_MERGED" --out pack
"""
import argparse
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .core import MQ, SCADA, TASKS, read_wav, resample, windows

SEED = 42


def split_groups(label_of_group):
    """70/15/15 split by GROUP, separately for each label, so no recording is in two splits."""
    import hashlib
    by_label = defaultdict(list)
    for g, lab in label_of_group.items():
        by_label[lab].append(g)
    out = {}
    for lab, groups in by_label.items():
        groups.sort(key=lambda g: hashlib.md5(f"{SEED}|{g}".encode()).hexdigest())
        n = len(groups)
        n_test = max(1, round(n * .15)) if n >= 2 else 0
        n_val = max(1, round(n * .15)) if n >= 3 else 0
        for i, g in enumerate(groups):
            out[g] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    return out


class Collector:
    def __init__(self):
        self.X, self.y, self.group, self.rec, self.split = [], [], [], [], []

    def add(self, w, label, group, rec, split=""):
        for row in w:
            self.X.append(row)
            self.y.append(label)
            self.group.append(group)
            self.rec.append(rec)
            self.split.append(split)

    def save(self, out, task, log):
        if not self.X:
            log(f"  {task:<12} no data found")
            return
        split = self.split
        if not all(split):
            table = split_groups({g: l for g, l in zip(self.group, self.y)})
            split = [table[g] for g in self.group]
        np.savez_compressed(out / f"{task}.npz", X=np.stack(self.X), y=np.array(self.y, str),
                            split=np.array(split, str), group=np.array(self.group, str),
                            rec=np.array(self.rec, str))
        counts = pd.Series(split).value_counts().to_dict()
        log(f"  {task:<12} {len(self.y):>7} windows, {len(set(self.y))} classes, "
            f"{len(set(self.group))} recordings/groups  {counts}")


def read_tables(folder, prefix, usecols, datasets):
    """Read a merged table in pieces and give back one whole source file at a time."""
    name, parts = None, []
    for path in sorted(Path(folder).glob(f"{prefix}_part*.csv")):
        have = pd.read_csv(path, nrows=0).columns
        cols = [c for c in usecols if c in have]
        for chunk in pd.read_csv(path, usecols=cols, chunksize=500_000, low_memory=False):
            chunk = chunk[chunk.source_dataset.isin(datasets)]
            for src, g in chunk.groupby("source_file", sort=False):
                if src != name and name is not None:
                    yield name, pd.concat(parts)
                    parts = []
                name = src
                parts.append(g)
    if name is not None:
        yield name, pd.concat(parts)


def build(data, out, max_windows=30, image_size=128, log=print):
    data, out = Path(data), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if not (data / "all_files.csv").exists():
        raise SystemExit(f"all_files.csv not found in {data}. Point --data at your DATASET_MERGED folder.")
    files = pd.read_csv(data / "all_files.csv", encoding="utf-8-sig", dtype=str).fillna("")
    meta = files.set_index("original_path").to_dict("index")
    tables = data / "tables"

    # one shared testbed split, so the three testbed sensors never disagree (needed for fusion)
    tb = files[(files.dataset == "testbed") & (files.role == "data")]

    def condition(row):
        return f"{row['topology']}|{row['leak_type']}|{row['flow_condition']}"

    tb_split = split_groups({condition(r): r["leak_type"] for r in tb.to_dict("records")})

    log("Reading vibration table ...")
    accel, mpu = Collector(), Collector()
    cols = ["source_dataset", "source_file", "label", "accel", "accel_x", "accel_y", "accel_z"]
    for src, g in read_tables(tables, "vibration", cols, ["testbed", "vib_mpu6050"]):
        r, lab = meta.get(src), str(g.label.iloc[0])
        if r is None:
            continue
        if r["dataset"] == "testbed":
            x = pd.to_numeric(g.accel, errors="coerce").dropna().to_numpy(np.float32)
            if len(x) >= 8192:
                c = condition(r)
                accel.add(windows(x, 8192, max_windows), lab, c, src, tb_split.get(c, "train"))
        elif lab in ("leak", "no_leak") and "accel_x" in g:
            x = g[["accel_x", "accel_y", "accel_z"]].apply(pd.to_numeric, errors="coerce").dropna()
            span = re.search(r"span\s*(\d+)", Path(src).stem, re.I)
            if len(x) >= 128:
                mpu.add(windows(x.to_numpy(np.float32).T, 128), lab,
                        "span" + (span.group(1) if span else src), src)
    accel.save(out, "accel", log)
    mpu.save(out, "mpu", log)

    log("Reading pressure table ...")
    press, scada = Collector(), Collector()
    cols = ["source_dataset", "source_file", "label", "segment_id"] + SCADA
    for src, g in read_tables(tables, "pressure_flow", cols, ["testbed", "scada"]):
        r = meta.get(src)
        if r is None:
            continue
        if r["dataset"] == "testbed":
            x = pd.to_numeric(g.pressure, errors="coerce").dropna().to_numpy(np.float32)
            if len(x) >= 8192:
                c = condition(r)
                press.add(windows(x, 8192, max_windows), str(g.label.iloc[0]), c, src,
                          tb_split.get(c, "train"))
        else:
            v = g.reindex(columns=SCADA).apply(pd.to_numeric, errors="coerce").fillna(0)
            for row, lab, seg in zip(v.to_numpy(np.float32), g.label, g.segment_id):
                scada.add(row[None, None], str(lab), f"segment{seg}", src)
    press.save(out, "pressure", log)
    scada.save(out, "scada", log)

    log("Reading audio ...")
    hydro, sound = Collector(), Collector()
    audio = files[files.new_path.str.startswith("audio/") & (files.role == "data")]
    for r in audio.to_dict("records"):
        try:
            x, fs = read_wav(data / r["new_path"])
        except Exception as e:
            log(f"  could not read {r['new_path']}: {e}")
            continue
        src = r["original_path"]
        if r["dataset"] == "testbed":
            c = condition(r)
            hydro.add(windows(resample(x, fs, 8000), 8000, max_windows), r["label"], c, src,
                      tb_split.get(c, "train"))
        if r["leak_binary"] in ("0", "1"):
            stem = Path(src).stem
            if r["dataset"] == "testbed":
                group, split = "tb|" + condition(r), tb_split.get(condition(r), "train")
            elif r["dataset"] == "ductile_iron":
                m = re.match(r"^(.*?)[_-]\d+-\d+((?:_\d+)?)$", stem)
                group, split = "di|" + (m.group(1) + m.group(2) if m else stem), ""
            else:
                m = re.match(r"^\d{3}_(\d{5})-", stem) or re.match(r"^(\d{5})_", stem)
                site = stem.split(".")[2] if stem.count(".") >= 2 else stem
                group, split = "hk|" + (m.group(1) if m else "site" + site), ""
            sound.add(windows(resample(x, fs, 4096), 4096, 10),
                      "leak" if r["leak_binary"] == "1" else "no_leak", group, src, split)
    hydro.save(out, "hydrophone", log)
    if sound.X:                       # testbed groups already have a split; split the others now
        rest = split_groups({g: l for g, l, s in zip(sound.group, sound.y, sound.split) if not s})
        sound.split = [s or rest[g] for g, s in zip(sound.group, sound.split)]
    sound.save(out, "sound", log)

    log("Reading GPLA-12 and gas tables ...")
    gpla, gas = Collector(), Collector()
    for path in sorted(tables.glob("acoustic_gpla12*.csv")):
        d = pd.read_csv(path)
        sig = d[[c for c in d.columns if re.fullmatch(r"s\d{4}", c)]].to_numpy(np.float32)
        seen = defaultdict(int)
        for row, lab in zip(sig, d.label):
            gpla.add(row[None, None], str(lab), f"{lab}_block{seen[lab] // 10}", "gpla")
            seen[lab] += 1
    gpla.save(out, "gpla", log)
    for path in sorted(tables.glob("gas_sensors*.csv")):
        d = pd.read_csv(path)
        for i, (row, lab) in enumerate(zip(d[MQ].to_numpy(np.float32), d.label)):
            num = d.sample_index.iloc[i] if "sample_index" in d else i
            gas.add(row[None, None], str(lab), f"{lab}_block{int(num) // 100}", "gas")
    gas.save(out, "gas", log)

    log("Reading thermal images ...")
    from PIL import Image
    thermal = Collector()
    img = files[(files.dataset == "multimodal_gas") & files.new_path.str.startswith("images/")]
    for r in img.to_dict("records"):
        a = np.asarray(Image.open(data / r["new_path"]).convert("RGB").resize((64, 64)), np.float32)
        num = re.match(r"(\d+)_", Path(r["original_path"]).name)
        thermal.add(a.transpose(2, 0, 1)[None], r["label"],
                    f"{r['label']}_block{int(num.group(1)) // 100 if num else 0}", r["original_path"])
    thermal.save(out, "gas_image", log)

    build_satellite(data, out, image_size, log)
    log(f"Training pack saved in {out.resolve()}")


def read_raster(path, size):
    """Read an image or mask as (channels, size, size)."""
    if path.suffix.lower() in (".tif", ".tiff"):
        import tifffile
        a = tifffile.imread(path)
    else:
        from PIL import Image
        a = np.asarray(Image.open(path))
    a = np.asarray(a, np.float32)
    if a.ndim == 2:
        a = a[None]
    elif a.shape[-1] <= 16:
        a = a.transpose(2, 0, 1)
    h, w = a.shape[1:]
    return a[:, np.linspace(0, h - 1, size).astype(int)][:, :, np.linspace(0, w - 1, size).astype(int)]


def build_satellite(data, out, size, log):
    root = data / "images" / "satellite"
    masks = {p.stem: p for p in (root / "masks").glob("*")} if (root / "masks").exists() else {}
    images = defaultdict(list)
    for folder in sorted(p for p in root.glob("*") if p.is_dir() and p.name != "masks"):
        for p in sorted(folder.iterdir()):
            images[p.stem].append(p)
    keys = sorted(set(masks) & set(images))
    if not keys:
        log("  satellite    no image + mask pairs found (names must match)")
        return
    X, Y, S, channels = [], [], [], None
    for k in keys:
        try:
            x = np.concatenate([read_raster(p, size) for p in images[k]])
            y = read_raster(masks[k], size)[:1] > 0
        except Exception as e:
            log(f"  satellite: skipped {k}: {e}")
            continue
        channels = channels or x.shape[0]
        if x.shape[0] != channels:
            continue
        X.append(np.nan_to_num(x))
        Y.append(y)
        S.append("val" if k.startswith("val_") and not k.startswith(("val_train", "val_test"))
                 else "test" if k.startswith(("val_test", "test")) else "train")
    if X:
        np.savez_compressed(out / "satellite.npz", X=np.stack(X), Y=np.stack(Y), split=np.array(S, str))
        log(f"  satellite    {len(X)} image/mask pairs, {channels} channel(s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="pack")
    ap.add_argument("--max-windows", type=int, default=30, help="windows kept per long recording")
    a = ap.parse_args()
    build(a.data, a.out, a.max_windows)
