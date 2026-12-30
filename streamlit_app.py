"""Pipeline leak dashboard.  Run:  streamlit run streamlit_app.py"""
import base64
import html
import io
import json
import tempfile
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch

from leakml import STUDENT
from leakml.core import (FUSION_TASKS, MQ, SCADA, TASKS, Bundle, UNet, available, fuse, leak_probability,
                         read_wav, resample, spectrogram, windows)

ROOT = Path(__file__).parent
BASE = ROOT / "my_results" if (ROOT / "my_results" / "models" / "metrics.json").exists() else ROOT
MODELS, FIGURES = BASE / "models", BASE / "figures"
NAVY, ORANGE, GREY = "#0b2545", "#d35400", "#b8c0cc"

if st.config.get_option("theme.base") != "light":
    for k, v in {"base": "light", "primaryColor": ORANGE, "backgroundColor": "#ffffff",
                 "secondaryBackgroundColor": "#f4f6f8", "textColor": "#111827"}.items():
        st.config.set_option("theme." + k, v)
    st.rerun()
st.set_page_config(page_title="Pipeline Leak Detection", layout="wide", initial_sidebar_state="collapsed")
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .25, "figure.dpi": 140})


def background():
    f = next((p for n in ("background.jpg", "background.jpeg", "background.png")
              for p in [ROOT / "assets" / n] if p.exists()), None)
    if not f:
        st.caption("Background picture not found: put it at assets/background.jpg")
        return ""
    kind = "png" if f.suffix == ".png" else "jpeg"
    data = base64.b64encode(f.read_bytes()).decode()
    return (".stApp{background:linear-gradient(rgba(255,255,255,.68),rgba(255,255,255,.78)),"
            f"url(data:image/{kind};base64,{data}) center/cover fixed #fff}}")


def style():
    st.markdown("<style>" + background() + """
header[data-testid="stHeader"]{background:transparent}
section[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"]{display:none}
.block-container{max-width:1150px;padding-top:2.5rem}
.head{background:#fff;border-top:8px solid #d35400;border-radius:12px;padding:20px 24px;text-align:center;
  box-shadow:0 4px 18px rgba(11,37,69,.15)}
.head .t{font-size:2rem;font-weight:900;color:#0b2545;line-height:1.25}
.head .n{font-size:1.45rem;font-weight:900;color:#000;margin-top:10px}
.head .s{font-weight:700;color:#4b5563}
div[role="radiogroup"]{flex-direction:row;flex-wrap:wrap;justify-content:center;gap:6px}
.st-key-menu div[role="radiogroup"]{background:#0b2545;border-radius:10px;padding:8px}
.st-key-menu div[role="radiogroup"] label{padding:8px 18px;border-radius:8px;margin:0}
.st-key-menu div[role="radiogroup"] label *{color:#fff!important;font-weight:800}
.st-key-menu div[role="radiogroup"] label:has(input:checked){background:#d35400}
.st-key-menu div[role="radiogroup"] label > div:first-child:not(:has(p)){display:none}
.st-key-menu,.st-key-menu [data-testid="stRadio"]{width:100%}
[data-testid="stFileUploaderDropzone"]{background:#fff;border:2px dashed #d35400;border-radius:12px;padding:22px}
[data-testid="stMetric"]{background:#fff;border:1px solid #d9dee6;border-left:6px solid #d35400;border-radius:10px;padding:12px}
.card{background:#fff;border:3px solid;border-radius:16px;padding:18px;text-align:center;margin:10px 0;
  box-shadow:0 4px 16px rgba(11,37,69,.12)}
.card .big{font-size:1.7rem;font-weight:900}
.card .note{font-size:1.05rem;font-weight:700;color:#111827;margin:6px 0}
.scan{background:#fff;border:1px solid #d9dee6;border-radius:12px;padding:20px;text-align:center;font-weight:800;color:#0b2545}
.scan .pipe{height:18px;border-radius:9px;margin:14px 8%;
  background:repeating-linear-gradient(90deg,#d35400 0 22px,#0b2545 22px 44px);animation:flow .6s linear infinite}
@keyframes flow{to{background-position:44px 0}}
</style>""", unsafe_allow_html=True)


def detecting():
    """Animation shown only while a newly uploaded file is being predicted."""
    box = st.empty()
    box.markdown('<div class="scan">DETECTING… analysing your sample<div class="pipe"></div></div>',
                 unsafe_allow_html=True)
    time.sleep(2)
    box.empty()


def once(key, f):
    """Run the animation one time for each new upload."""
    mark = (f.name, f.size, getattr(f, "file_id", ""))
    if st.session_state.get(key) != mark:
        st.session_state[key] = mark
        detecting()


def pct(v):
    return f"{min(float(v), .995):.1%}"


@st.cache_resource
def load(task, stamp):
    return Bundle(MODELS, task)


def bundle(task):
    return load(task, (MODELS / f"{task}.pt").stat().st_mtime)


def metrics():
    f = MODELS / "metrics.json"
    return json.loads(f.read_text()) if f.exists() else {}


def nice(c):
    return c.replace("_", " ").capitalize()


def header():
    e = {k: html.escape(str(v)) for k, v in STUDENT.items()}
    st.markdown(f'<div class="head"><div class="t">{e["topic"]}</div><div class="n">{e["name"]} &nbsp;|&nbsp; '
                f'MATRIC NO: {e["matric"]}</div><div class="s">{e["degree"]} &nbsp;|&nbsp; {e["school"]}</div></div>',
                unsafe_allow_html=True)
    if metrics().get("demo"):
        st.warning("DEMO models (very small training sample). Their answers are not reliable.")


def bar_chart(classes, p, label="Probability (%)"):
    order = np.argsort(p)
    v = np.minimum(np.asarray(p)[order], .995) * 100
    names = [nice(classes[i]) for i in order]
    fig, ax = plt.subplots(figsize=(9, .55 * len(classes) + 1))
    colours = ["#1e8449" if n.lower() in ("no leak", "normal", "background", "nogas") else "#c0392b" for n in names]
    bars = ax.barh(names, v, color=colours)
    ax.bar_label(bars, labels=[f"{x:.1f}%" for x in v], padding=4, fontweight="bold")
    ax.set(xlim=(0, 115), xlabel=label)
    ax.tick_params(labelsize=11)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def risk(leak):
    """Simple rule on the leak probability (advice only, not a trained severity model)."""
    if leak >= .8:
        return ("CRITICAL", "#c0392b", ["Alert the control room and field team now.",
                "Isolate or reduce pressure on the section, following your emergency procedure.",
                "Keep people and ignition sources away until it has been inspected."])
    if leak >= .5:
        return ("WARNING", "#d35400", ["Send a technician to inspect this section soon.",
                "Record again and check with a second sensor.", "Watch pressure and flow closely."])
    if leak >= .3:
        return ("WATCH", "#b9770e", ["Not conclusive. Take another recording.", "Check with a second sensor."])
    return ("NORMAL", "#1e8449", ["No leak seen in this recording. This does not prove the pipe is sound.",
                "Continue routine monitoring."])


def show_card(title, colour, leak=None, note="", caption="leak probability"):
    gauge = ""
    if leak is not None:
        v = min(leak, .995)
        gauge = (f'<svg viewBox="0 0 220 130" width="260"><path d="M20 110 A90 90 0 0 1 200 110" fill="none" '
                 f'stroke="#e5e7eb" stroke-width="22"/><path d="M20 110 A90 90 0 0 1 200 110" fill="none" '
                 f'stroke="{colour}" stroke-width="22" stroke-dasharray="{282.7 * v:.1f} 283"/>'
                 f'<text x="110" y="100" text-anchor="middle" font-size="32" font-weight="900" fill="{colour}">'
                 f'{v:.1%}</text><text x="110" y="126" text-anchor="middle" font-size="13" fill="#374151">'
                 f'{caption}</text></svg>')
    st.markdown(f'<div class="card" style="border-color:{colour}"><div class="big" style="color:{colour}">'
                f'{html.escape(title)}</div><div class="note">{html.escape(note)}</div>{gauge}</div>'.replace("\n", " "),
                unsafe_allow_html=True)


def signal_plots(x, fs):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 2.8))
    step = max(x.shape[1] // 5000, 1)
    t = np.arange(0, x.shape[1], step) / fs
    for row in x:
        a.plot(t, row[::step], lw=.6, color=NAVY)
        b.semilogy(np.fft.rfftfreq(len(row), 1 / fs), np.abs(np.fft.rfft(row - row.mean())) + 1e-9, lw=.6,
                   color=ORANGE)
    a.set(title="Your signal", xlabel="Time (s)")
    b.set(title="Frequency content", xlabel="Frequency (Hz)")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def read_signal_file(name, data, task):
    """Return (channels x length, sampling rate) for a .wav, .raw or .csv file."""
    target = TASKS[task]["fs"]
    if name.lower().endswith((".wav", ".raw")):
        x, fs = read_wav(data, raw=name.lower().endswith(".raw"))
        return resample(x, fs, target)[None], target
    d = pd.read_csv(io.BytesIO(data), encoding="utf-8-sig")
    d = d.apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all").dropna()
    original = pd.read_csv(io.BytesIO(data), encoding="utf-8-sig", nrows=5)
    names = [str(c).lower().replace("(g)", "").strip() for c in original.columns]
    if {"new_path", "original_path"} & set(names):
        raise ValueError("this is the dataset file list, not a sensor recording.")
    if task == "gpla" and d.shape[1] < 1000:
        raise ValueError("a GPLA-12 sample needs one row with about 1460 signal values.")
    if task not in ("gpla", "mpu"):
        known = {"value", "accel", "pressure", "amplitude"} & set(names)
        if len(d) < 1000 or (not known and len(names) > 2):
            raise ValueError("this is not a sensor recording (it needs a signal column and 1000+ readings).")
    if task == "gpla":
        values = d.to_numpy(np.float32)
        s_cols = [c for c in d.columns if str(c).startswith("s0")]
        x = d[s_cols].iloc[0].to_numpy(np.float32) if s_cols else (values[0] if values.shape[1] > 100
                                                                    else values[:, -1])
        return x[None], target
    cols = {c: str(c).lower().replace("(g)", "").strip() for c in d.columns}
    fs = target
    time = next((c for c, n in cols.items() if n.startswith("time") or n == "sample"), None)
    if time is not None and len(d) > 2:
        step = float(np.median(np.diff(d[time].to_numpy(float))))
        if "(ms)" in str(time).lower():
            step /= 1000
        if step > 0:
            fs = 1 / step
    if task == "mpu":
        xyz = [next((c for c, n in cols.items() if n in (a, f"a{a}", f"accel_{a}")), None) for a in "xyz"]
        if None in xyz:
            raise ValueError("This model needs three columns: x, y, z")
        return d[xyz].to_numpy(np.float32).T, target
    wanted = [c for c, n in cols.items() if n in ("value", "accel", "pressure", "amplitude")]
    col = wanted[0] if wanted else [c for c in d.columns if c != time][-1]
    x = d[col].to_numpy(np.float32)
    return resample(x, fs, target)[None].astype(np.float32), target


def predict_signal(task, name, data):
    b = bundle(task)
    x, fs = read_signal_file(name, data, task)
    w = windows(x, TASKS[task]["win"], 60)
    if not len(w):
        raise ValueError("The file has no readings")
    return b, x, fs, b.proba(w)


def verdict(classes, p):
    top = int(p.argmax())
    leak = leak_probability(classes, p)
    found = f"Most likely: {nice(classes[top])} ({pct(p[top])} confidence)"
    if leak is None:
        show_card(nice(classes[top]).upper(), NAVY, note=found)
        return
    level, colour, actions = risk(leak)
    title = f"{level}: LEAK SUSPECTED" if leak >= .5 else f"{level}: NO LEAK SUSPECTED"
    show_card(title, colour, leak, found)
    st.markdown("#### What to do\n" + "\n".join(f"- {a}" for a in actions))
    st.caption("Advice follows a simple probability rule. Confirm on site before acting on a real pipeline.")


def guess_task(name, data):
    """Work out the sensor type from the file name or CSV columns. None if it cannot be told."""
    lower = name.lower()
    prefix = lower.split("__")[0]
    if "__" in lower and prefix in TASKS:
        return prefix
    if lower.endswith((".png", ".jpg", ".jpeg")):
        return "gas_image"
    if lower.endswith(".raw"):
        return "hydrophone"
    if lower.endswith(".csv"):
        try:
            cols = {str(c).lower().replace("(g)", "").strip()
                    for c in pd.read_csv(io.BytesIO(data), encoding="utf-8-sig", nrows=2).columns}
        except Exception:
            return None
        if "mq2" in cols:
            return "gas"
        if {"pressure", "flow_rate"} <= cols:
            return "scada"
        if {"x", "y", "z"} <= cols:
            return "mpu"
        if "s0001" in cols:
            return "gpla"
    return None


def show_result(task, name, data):
    kind = TASKS[task]["kind"]
    if kind == "table":
        b = bundle(task)
        cols = MQ if task == "gas" else SCADA
        d = pd.read_csv(io.BytesIO(data))
        d.columns = [c.lower() for c in d.columns]
        missing = [c for c in cols if c not in d]
        if missing:
            raise ValueError("missing columns: " + ", ".join(missing))
        prob = b.proba(d[cols].fillna(0).to_numpy(np.float32)[:, None, None])
        x = None
        out = d[cols].assign(prediction=[nice(b.classes[i]) for i in prob.argmax(1)])
    elif kind == "image":
        from PIL import Image
        b = bundle(task)
        img = Image.open(io.BytesIO(data)).convert("RGB")
        st.image(img, width=320)
        prob = b.proba(np.asarray(img.resize((64, 64)), np.float32).transpose(2, 0, 1)[None])
        x = out = None
    else:
        b, x, fs, prob = predict_signal(task, name, data)
        out = None
    p = prob.mean(0)
    verdict(b.classes, p)
    st.markdown("#### Leak types compared")
    bar_chart(b.classes, p)
    if len(prob) > 1:
        st.markdown("#### Result through the recording")
        fig, ax = plt.subplots(figsize=(10, 3))
        for i, c in enumerate(b.classes):
            if i == p.argmax() or p[i] > .05:
                ax.plot(range(1, len(prob) + 1), np.minimum(prob[:, i], .995) * 100, label=nice(c), lw=1.8)
        ax.set(xlabel="Part of recording", ylabel="Probability (%)", ylim=(0, 105))
        ax.legend(ncol=3, fontsize=8)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    if x is not None:
        st.markdown("#### Your signal")
        signal_plots(x, fs)
    if out is None:
        out = pd.DataFrame([{"file": name, "result": nice(b.classes[int(p.argmax())]), "confidence": pct(p.max())}])
    else:
        st.dataframe(out, hide_index=True)
    st.download_button("Download result (CSV)", out.to_csv(index=False), "result.csv", "text/csv", key=f"dl_{task}")


def page_detect():
    tasks = available(MODELS)
    if not tasks:
        st.warning("No trained models found.")
        return
    f = st.file_uploader("Upload your sample", type=["csv", "wav", "raw", "png", "jpg", "jpeg"], key="up_detect")
    if not f:
        return
    data = f.getvalue()
    guess = guess_task(f.name, data)
    if guess == "gas_image" and guess not in tasks:
        st.info("For a photo of a pipe, open the PIPE PHOTO tab at the top.")
        return
    if guess and guess not in tasks:
        st.error(f"This looks like {TASKS[guess]['title']} data, but no model was trained for it.")
        return
    task = st.selectbox("Sensor type of this file", tasks, index=tasks.index(guess) if guess else None,
                        format_func=lambda t: TASKS[t]["title"], placeholder="Choose the sensor that recorded it",
                        key=f"type_{f.name}")
    if not task:
        st.info("I cannot tell which sensor recorded this file. Choose it above.")
        return
    if guess and task != guess:
        st.error(f"Wrong sensor type. This file looks like {TASKS[guess]['title']} data, "
                 f"so the {TASKS[task]['title']} model would give a false answer.")
        return
    once("seen_detect", f)
    try:
        show_result(task, f.name, data)
    except Exception as e:
        st.error(f"Could not read this file: {e}")


def page_fusion():
    tasks = [t for t in FUSION_TASKS if t in available(MODELS)]
    if len(tasks) < 2:
        st.warning("Fusion needs at least two trained testbed models.")
        return
    st.write("Upload recordings from the **same test condition**, one for each sensor.")
    results = {}
    for col, task in zip(st.columns(len(tasks)), tasks):
        with col:
            f = st.file_uploader(TASKS[task]["title"], type=["csv", "wav", "raw"], key=f"fu_{task}")
        if not f:
            continue
        guess = guess_task(f.name, f.getvalue())
        if guess and guess != task:
            col.error(f"Wrong box: this looks like {TASKS[guess]['title']} data.")
            continue
        once(f"seen_{task}", f)
        try:
            b, x, fs, prob = predict_signal(task, f.name, f.getvalue())
            results[task] = (b.classes, prob.mean(0))
        except Exception as e:
            col.error(str(e))
    if not results:
        return
    st.markdown("### What each sensor says")
    for col, (task, (classes, p)) in zip(st.columns(len(results)), results.items()):
        with col:
            leak = leak_probability(classes, p)
            show_card(nice(classes[int(p.argmax())]).upper(), risk(leak)[1], leak, TASKS[task]["title"])
            bar_chart(classes, p)
    if len(results) < 2:
        st.info("Upload a second sensor to get the combined result.")
        return
    st.markdown("### Combined result")
    classes, p = fuse(results, (metrics().get("fusion") or {}).get("weights", {}))
    verdict(classes, p)
    bar_chart(classes, p)


def video_predict(path, model):
    """Leak probability for each short clip, using the trained video model (leakml/video.py)."""
    from leakml.core import Net2D
    from leakml.video import clips
    net = Net2D(1, 2)
    net.load_state_dict(torch.load(model, map_location="cpu", weights_only=True))
    net.eval()
    x = clips(path)
    if not len(x):
        raise ValueError("Could not read the video")
    with torch.no_grad():
        return net(torch.from_numpy(x)).softmax(1).numpy()[:, 1]


def page_video():
    model = next((p for p in (MODELS / "video.pt", ROOT / "my_results" / "models" / "video.pt") if p.exists()), None)
    if not model:
        st.warning("No video model found. Run Step 7B in your notebook to create my_results/models/video.pt.")
        return
    f = st.file_uploader("Upload your video", type=["mp4", "avi", "mov", "mkv", "wmv"])
    if not f:
        return
    once("seen_video", f)
    import cv2
    with tempfile.NamedTemporaryFile(suffix=Path(f.name).suffix, delete=False) as tmp:
        tmp.write(f.getvalue())
    try:
        with st.spinner("Predicting..."):
            scores = video_predict(tmp.name, model)
    except Exception as e:
        Path(tmp.name).unlink(missing_ok=True)
        st.error(f"Could not predict this video: {e}")
        return
    cap = cv2.VideoCapture(tmp.name)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for i in np.linspace(0, max(total - 1, 0), 40).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if ok:
            frames.append(cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (480, 360)))
    cap.release()
    Path(tmp.name).unlink(missing_ok=True)
    if len(frames) < 3:
        st.error("Could not read the video.")
        return
    stack = np.stack(frames).astype(np.float32)
    background = np.median(stack, 0)
    masks = [cv2.GaussianBlur(np.abs(fr - background), (9, 9), 0) > 12 for fr in stack]
    share = np.array([m.mean() for m in masks])
    i = int(share.argmax())
    colour = np.stack([stack[i]] * 3, -1)
    colour[masks[i]] = .5 * colour[masks[i]] + .5 * np.array([220, 40, 40])
    leak = float(scores.mean())
    classes, p = ["no_leak", "leak"], np.array([1 - leak, leak])
    verdict(classes, p)
    bar_chart(classes, p)
    n = range(1, len(scores) + 1)
    fig, ax = plt.subplots(figsize=(10, 2.8))
    ax.fill_between(n, np.minimum(scores, .995) * 100, color=ORANGE, alpha=.3)
    ax.plot(n, np.minimum(scores, .995) * 100, color=ORANGE, marker="o", ms=3)
    ax.axhline(50, color=NAVY, ls="--", lw=1)
    ax.set(title="Leak probability through the video (above the dashed line = leak)",
           xlabel="Part of video", ylabel="Leak probability (%)", ylim=(0, 100))
    st.pyplot(fig)
    plt.close(fig)
    a, b = st.columns(2)
    a.image(frames[i], caption="Frame with most movement")
    b.image(colour.astype(np.uint8), caption="Moving regions in red (movement view only)")


LEAK_TEXT = ["a photo of a leaking pipe with water, oil or gas escaping",
             "a photo of a burst or cracked pipe with a spill around it"]
SOUND_TEXT = ["a photo of an intact dry pipe with no leak", "a photo of a clean pipeline in good condition"]
OTHER_TEXT = ["a photo that does not show any pipe"]


@st.cache_resource(show_spinner="Loading the photo model (first time downloads about 600 MB)...")
def photo_model():
    from transformers import pipeline
    return pipeline("zero-shot-image-classification", model="openai/clip-vit-base-patch32")


def page_photo():
    st.write("Upload a normal photo of a pipe. This uses a **general-purpose AI (CLIP)**, not a model "
             "trained in this research.")
    f = st.file_uploader("Upload a pipe photo", type=["jpg", "jpeg", "png", "webp", "bmp"], key="up_photo")
    if not f:
        return
    from PIL import Image, ImageOps
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(f.getvalue()))).convert("RGB")
    except Exception as e:
        st.error(f"Could not open this picture: {e}")
        return
    st.image(img, width=420)
    once("seen_photo", f)
    try:
        found = photo_model()(img, candidate_labels=LEAK_TEXT + SOUND_TEXT + OTHER_TEXT,
                              hypothesis_template="{}")
    except ImportError:
        st.error("One package is missing. In the terminal run:  pip install transformers  "
                 "then start the app again.")
        return
    except Exception as e:
        st.error(f"The photo model could not run (the first run needs internet): {e}")
        return
    score = {r["label"]: r["score"] for r in found}
    leak = sum(score[t] for t in LEAK_TEXT)
    sound = sum(score[t] for t in SOUND_TEXT)
    if sum(score[t] for t in OTHER_TEXT) > max(leak, sound):
        show_card("NO PIPE RECOGNISED", NAVY, note="Upload a clear photo that shows the pipe.")
        return
    v = leak / (leak + sound)
    if v >= .65:
        title, colour, advice = "LEAK LIKELY", "#c0392b", "Inspect this pipe now and follow your safety procedure."
    elif v > .35:
        title, colour, advice = "NOT SURE", "#b9770e", "Take a closer, clearer photo and check the pipe on site."
    else:
        title, colour, advice = "NO LEAK SEEN", "#1e8449", "A photo cannot show hidden or gas leaks. Keep monitoring."
    show_card(title, colour, v, advice, "leak match score")
    bar_chart(["leak", "no_leak"], np.array([v, 1 - v]), "Match score (%)")


def page_satellite():
    path = MODELS / "satellite_unet.pt"
    if not path.exists():
        st.warning("No satellite model yet. It is created by the satellite notebook when image and mask pairs are found.")
        return
    info = torch.load(path, map_location="cpu", weights_only=True)
    f = st.file_uploader("Satellite image (same format as the training images)", type=["tif", "tiff", "png"])
    if not f:
        return
    from leakml.pack import read_raster
    with tempfile.NamedTemporaryFile(suffix=Path(f.name).suffix, delete=False) as tmp:
        tmp.write(f.getvalue())
    x = np.nan_to_num(read_raster(Path(tmp.name), 128))
    Path(tmp.name).unlink(missing_ok=True)
    if x.shape[0] != info["channels"]:
        st.error(f"The model needs {info['channels']} band(s); this file has {x.shape[0]}.")
        return
    net = UNet(info["channels"])
    net.load_state_dict(info["state"])
    net.eval()
    detecting()
    with torch.no_grad():
        z = (torch.from_numpy(x[None]) - info["mean"]) / info["std"]
        p = torch.sigmoid(net(z.float()))[0, 0].numpy()
    view = (x[0] - x[0].min()) / (np.ptp(x[0]) + 1e-9)
    a, b = st.columns(2)
    mask = p > .5
    area = float(mask.mean())
    found = int(mask.sum()) >= 20
    a.image(view, caption="Your image (band 1)", width=360)
    over = np.stack([view] * 3, -1)
    over[mask] = .4 * over[mask] + .6 * np.array([.85, .1, .1])
    b.image(np.clip(over, 0, 1), caption="Predicted plume in red", width=360)
    a, b, c = st.columns(3)
    a.metric("Result", "Plume detected" if found else "No plume detected")
    b.metric("Plume area", f"{area:.1%}")
    c.metric("Model score in red area" if found else "Highest pixel score", pct(p[mask].mean() if found else p.max()))
    if found:
        st.error("LEAK (METHANE PLUME) SUSPECTED")
    else:
        st.success("NO PLUME SUSPECTED")
    if area > .5:
        st.warning("The model marked most of the picture. Do not trust this result.")
    bar_chart(["plume", "background"], np.array([area, 1 - area]), "Share of picture")
    score = metrics().get("satellite")
    if score:
        st.caption(f"Model test score on unseen images: IoU {score['iou']:.2f}, Dice {score['dice']:.2f}")


style()
header()
PAGES = {"DETECT LEAK": page_detect, "PIPE PHOTO": page_photo, "MULTIMODAL": page_fusion, "VIDEO": page_video,
         "SATELLITE": page_satellite}
with st.container(key="menu"):
    choice = st.radio("Menu", list(PAGES), horizontal=True, label_visibility="collapsed")
PAGES[choice]()
