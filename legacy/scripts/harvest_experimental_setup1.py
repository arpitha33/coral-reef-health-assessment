#!/usr/bin/env python3
"""
harvest_experimental_setup.py

Collects EVERY hyperparameter / environment detail needed for the paper's
Experimental Setup section, in one run. Reads from the actual files on disk.
Prints "NOT FOUND" for anything genuinely absent -- never invents a value.

Run:  python3 harvest_experimental_setup.py
(from anywhere; it searches ~/coral_project and standard locations)
"""

import os, sys, glob, subprocess, re, json

HOME = os.path.expanduser("~")
ROOT = os.path.join(HOME, "coral_project")

def hr(title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)

def find_files(patterns, search_root=ROOT):
    hits = []
    for pat in patterns:
        hits += glob.glob(os.path.join(search_root, "**", pat), recursive=True)
    # also search a bit wider for args.yaml / bytetrack.yaml
    if not hits:
        for pat in patterns:
            hits += glob.glob(os.path.join(HOME, "**", pat), recursive=True)
    return sorted(set(hits))

# ---------------------------------------------------------------------------
hr("IMPLEMENTATION ENVIRONMENT")

print(f"Python version: {sys.version.split()[0]}")

def pkg_version(mod):
    try:
        m = __import__(mod)
        return getattr(m, "__version__", "installed (no __version__)")
    except Exception:
        return "NOT INSTALLED / NOT FOUND"

print(f"PyTorch (torch):        {pkg_version('torch')}")
print(f"Ultralytics (YOLO):     {pkg_version('ultralytics')}")
print(f"NumPy:                  {pkg_version('numpy')}")
print(f"scikit-learn:           {pkg_version('sklearn')}")
print(f"OpenCV (cv2):           {pkg_version('cv2')}")

# CUDA / GPU
try:
    import torch
    print(f"CUDA available:         {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version (torch):   {torch.version.cuda}")
        print(f"GPU device:             {torch.cuda.get_device_name(0)}")
    else:
        print("GPU device:             none visible to torch (LSTM trained on CPU)")
except Exception as e:
    print(f"CUDA/GPU:               could not query ({e})")

# OS
try:
    osr = subprocess.run(["lsb_release", "-d"], capture_output=True, text=True).stdout.strip()
    print(f"Operating system:       {osr or 'NOT FOUND'}")
except Exception:
    print(f"Operating system:       {sys.platform} (lsb_release unavailable)")

try:
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version",
                          "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    print(f"nvidia-smi GPU:         {smi or 'NOT FOUND (no local NVIDIA GPU)'}")
except Exception:
    print("nvidia-smi GPU:         NOT FOUND (nvidia-smi not present)")

# ---------------------------------------------------------------------------
hr("YOLOv8s TRAINING  (from args.yaml)")

args_files = find_files(["args.yaml"])
if not args_files:
    print("args.yaml: NOT FOUND anywhere under ~/coral_project or ~")
    print("  -> If YOLO was trained on Kaggle, download the run folder's args.yaml,")
    print("     or check runs/detect/train*/args.yaml")
else:
    for af in args_files:
        print(f"\n--- {af} ---")
        try:
            import yaml
            with open(af) as f:
                cfg = yaml.safe_load(f)
            keys = ["model", "imgsz", "epochs", "batch", "optimizer", "lr0", "lrf",
                    "momentum", "weight_decay", "warmup_epochs", "box", "cls", "dfl",
                    "conf", "iou", "patience", "seed", "amp", "cos_lr", "dropout",
                    "mosaic", "mixup", "hsv_h", "hsv_s", "hsv_v", "fliplr", "flipud",
                    "degrees", "translate", "scale", "device", "workers"]
            for k in keys:
                print(f"  {k:16s}: {cfg.get(k, 'NOT FOUND')}")
        except ImportError:
            print("  (pyyaml not installed -- dumping raw file instead)")
            with open(af) as f:
                print(f.read())
        except Exception as e:
            print(f"  could not parse: {e}; dumping raw:")
            with open(af) as f:
                print(f.read())

# also look for YOLO results.csv to confirm best epoch / final metrics
res_files = find_files(["results.csv"])
if res_files:
    hr("YOLOv8s RESULTS  (from results.csv -- last + best rows)")
    for rf in res_files:
        print(f"\n--- {rf} ---")
        try:
            with open(rf) as f:
                lines = [l.strip() for l in f if l.strip()]
            header = lines[0]
            print(f"  header: {header}")
            print(f"  last row: {lines[-1]}")
            # try to find best mAP50 row
            cols = [c.strip() for c in header.split(",")]
            map_idx = next((i for i, c in enumerate(cols) if "mAP50(B)" in c or "metrics/mAP50(B)" in c), None)
            if map_idx is not None:
                best = max(lines[1:], key=lambda r: float(r.split(",")[map_idx]) if r.split(",")[map_idx].replace(".","",1).replace("-","",1).isdigit() else -1)
                print(f"  best mAP50 row: {best}")
        except Exception as e:
            print(f"  could not read: {e}")

# ---------------------------------------------------------------------------
hr("BYTETRACK  (from bytetrack.yaml)")

bt_files = find_files(["bytetrack.yaml"])
# ultralytics ships one internally too
try:
    import ultralytics, pathlib
    pkg_bt = os.path.join(os.path.dirname(ultralytics.__file__), "cfg", "trackers", "bytetrack.yaml")
    if os.path.exists(pkg_bt):
        bt_files.append(pkg_bt + "  (ultralytics default)")
except Exception:
    pass

if not bt_files:
    print("bytetrack.yaml: NOT FOUND (you may be using ultralytics' built-in default)")
else:
    for bf in bt_files:
        real = bf.split("  ")[0]
        print(f"\n--- {bf} ---")
        try:
            with open(real) as f:
                print(f.read())
        except Exception as e:
            print(f"  could not read: {e}")

print("\nNOTE: your tracking SCRIPTS also set a conf floor at call time.")
print("Grepping tracking scripts for CONF_THRESH / conf= ...")
for scr in find_files(["run_tracking*.py", "finalize_*.py", "pipeline.py"]):
    try:
        with open(scr) as f:
            for ln in f:
                if re.search(r"CONF_THRESH|conf\s*=|MIN_FRAMES|track_buffer|match_thresh", ln):
                    print(f"  {os.path.basename(scr)}: {ln.strip()}")
    except Exception:
        pass

# ---------------------------------------------------------------------------
hr("Bi-LSTM  (from the training script source)")

lstm_scripts = find_files(["lstm_final_demo.py", "lstm_attention_fixed.py"])
if not lstm_scripts:
    print("LSTM training script: NOT FOUND")
else:
    scr = lstm_scripts[0]
    print(f"Reading: {scr}\n")
    with open(scr) as f:
        src = f.read()

    def grab(pattern, label):
        m = re.search(pattern, src)
        print(f"  {label:22s}: {m.group(1) if m else 'NOT FOUND'}")

    # CRITICAL: layer count -- does nn.LSTM set num_layers?
    lstm_line = re.search(r"nn\.LSTM\([^)]*\)", src)
    print(f"  nn.LSTM call         : {lstm_line.group(0) if lstm_line else 'NOT FOUND'}")
    if lstm_line and "num_layers" not in lstm_line.group(0):
        print("    >> num_layers NOT set -> PyTorch default = 1 layer.")
        print("    >> CONTRADICTS paper/diagram claim of '2 layers' -- RESOLVE THIS.")
    elif lstm_line:
        print("    >> num_layers IS set -> matches a multi-layer claim if it says 2.")

    grab(r"SEQ_LEN\s*=\s*(\d+)", "SEQ_LEN")
    grab(r"STRIDE\s*=\s*(\d+)", "STRIDE (window)")
    grab(r"hidden_dim\s*=\s*(\d+)", "hidden_dim (default)")
    grab(r"attn_dim\s*=\s*(\d+)", "attn_dim")
    grab(r"dropout\s*=\s*([\d.]+)", "dropout")
    grab(r"batch_size\s*=\s*(\d+)", "batch_size")
    grab(r"lr\s*=\s*([\d.eE-]+)", "learning rate")
    grab(r"epochs\s*=\s*(\d+)", "epochs")
    grab(r"patience\s*=\s*(\d+)", "early stop patience")
    grab(r"max_norm\s*=\s*([\d.]+)", "grad clip max_norm")
    grab(r"manual_seed\((\d+)\)", "torch seed")
    grab(r"ReduceLROnPlateau\([^)]*factor\s*=\s*([\d.]+)", "scheduler factor")
    grab(r"ReduceLROnPlateau\([^)]*patience\s*=\s*(\d+)", "scheduler patience")
    grab(r"weight_decay\s*=\s*([\d.eE-]+)", "weight_decay")
    print(f"  Adam used            : {'YES' if 'Adam' in src else 'NOT FOUND'}")
    print(f"  Focal loss present   : {'YES (in grid)' if 'FocalLoss' in src or 'focal' in src else 'NOT FOUND'}")
    print(f"  Weighted CE present  : {'YES' if 'CrossEntropyLoss' in src else 'NOT FOUND'}")
    print(f"  Grid search present  : {'YES' if 'grid' in src.lower() else 'NOT FOUND'}")
    is_cpu = ("torch.device('cpu')" in src) or ('torch.device("cpu")' in src)
    print(f"  Device               : {'CPU' if is_cpu else 'NOT FOUND / not cpu'}")

hr("DONE")
print("Paste this entire output back. Anything still 'NOT FOUND' either doesn't")
print("exist in your files (state 'Not found' in the paper) or lives on Kaggle")
print("(args.yaml / results.csv from the YOLO run).")
