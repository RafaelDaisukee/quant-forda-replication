import hashlib
import json
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from scipy.io import loadmat

BASE_URL = "https://raw.githubusercontent.com/s-whynot/CWRU-dataset/main/"
OUT_DIR = Path("data/cwru")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = [
    ("Normal", 0, [
        "Normal/97_Normal_0.mat",
        "Normal/98_Normal_1.mat",
        "Normal/99_Normal_2.mat",
        "Normal/100_Normal_3.mat",
    ]),
    ("B007", 1, [
        "12k_Drive_End_Bearing_Fault_Data/B/007/118_0.mat",
        "12k_Drive_End_Bearing_Fault_Data/B/007/119_1.mat",
        "12k_Drive_End_Bearing_Fault_Data/B/007/120_2.mat",
        "12k_Drive_End_Bearing_Fault_Data/B/007/121_3.mat",
    ]),
    ("B014", 2, [
        "12k_Drive_End_Bearing_Fault_Data/B/014/185_0.mat",
        "12k_Drive_End_Bearing_Fault_Data/B/014/186_1.mat",
        "12k_Drive_End_Bearing_Fault_Data/B/014/187_2.mat",
        "12k_Drive_End_Bearing_Fault_Data/B/014/188_3.mat",
    ]),
    ("B021", 3, [
        "12k_Drive_End_Bearing_Fault_Data/B/021/222_0.mat",
        "12k_Drive_End_Bearing_Fault_Data/B/021/223_1.mat",
        "12k_Drive_End_Bearing_Fault_Data/B/021/224_2.mat",
        "12k_Drive_End_Bearing_Fault_Data/B/021/225_3.mat",
    ]),
    ("IR007", 4, [
        "12k_Drive_End_Bearing_Fault_Data/IR/007/105_0.mat",
        "12k_Drive_End_Bearing_Fault_Data/IR/007/106_1.mat",
        "12k_Drive_End_Bearing_Fault_Data/IR/007/107_2.mat",
        "12k_Drive_End_Bearing_Fault_Data/IR/007/108_3.mat",
    ]),
    ("IR014", 5, [
        "12k_Drive_End_Bearing_Fault_Data/IR/014/169_0.mat",
        "12k_Drive_End_Bearing_Fault_Data/IR/014/170_1.mat",
        "12k_Drive_End_Bearing_Fault_Data/IR/014/171_2.mat",
        "12k_Drive_End_Bearing_Fault_Data/IR/014/172_3.mat",
    ]),
    ("IR021", 6, [
        "12k_Drive_End_Bearing_Fault_Data/IR/021/209_0.mat",
        "12k_Drive_End_Bearing_Fault_Data/IR/021/210_1.mat",
        "12k_Drive_End_Bearing_Fault_Data/IR/021/211_2.mat",
        "12k_Drive_End_Bearing_Fault_Data/IR/021/212_3.mat",
    ]),
    ("OR007", 7, [
        "12k_Drive_End_Bearing_Fault_Data/OR/007/@6/130@6_0.mat",
        "12k_Drive_End_Bearing_Fault_Data/OR/007/@6/131@6_1.mat",
        "12k_Drive_End_Bearing_Fault_Data/OR/007/@6/132@6_2.mat",
        "12k_Drive_End_Bearing_Fault_Data/OR/007/@6/133@6_3.mat",
    ]),
    ("OR014", 8, [
        "12k_Drive_End_Bearing_Fault_Data/OR/014/197@6_0.mat",
        "12k_Drive_End_Bearing_Fault_Data/OR/014/198@6_1.mat",
        "12k_Drive_End_Bearing_Fault_Data/OR/014/199@6_2.mat",
        "12k_Drive_End_Bearing_Fault_Data/OR/014/200@6_3.mat",
    ]),
    ("OR021", 9, [
        "12k_Drive_End_Bearing_Fault_Data/OR/021/@6/234_0.mat",
        "12k_Drive_End_Bearing_Fault_Data/OR/021/@6/235_1.mat",
        "12k_Drive_End_Bearing_Fault_Data/OR/021/@6/236_2.mat",
        "12k_Drive_End_Bearing_Fault_Data/OR/021/@6/237_3.mat",
    ]),
]

WINDOW_LEN = 500
WINDOWS_PER_FILE = 100
REQUIRED_SAMPLES = WINDOW_LEN * WINDOWS_PER_FILE


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


import re

def verify_mat(path, source_rel_path):
    data = loadmat(path)
    de_keys = sorted([k for k in data.keys() if k.endswith("_DE_time")])
    if not de_keys:
        raise ValueError(f"{path}: no _DE_time key found")
    if len(de_keys) == 1:
        key = de_keys[0]
    else:
        m = re.match(r"^(\d+)", Path(source_rel_path).name)
        if not m:
            raise ValueError(f"{path}: ambiguous keys {de_keys}")
        rec_id = int(m.group(1))
        matched = [k for k in de_keys if f"X{rec_id:03d}_DE_time" == k or f"X{rec_id}_DE_time" == k]
        if len(matched) != 1:
            raise ValueError(f"{path}: could not uniquely match rec_id={rec_id} in {de_keys}")
        key = matched[0]
    sig = np.asarray(data[key], dtype=np.float32).squeeze()
    if sig.ndim != 1 or len(sig) < REQUIRED_SAMPLES:
        raise ValueError(f"{path}: invalid signal shape {sig.shape}")
    if not np.isfinite(sig).all():
        raise ValueError(f"{path}: non-finite values detected")
    return key, sig


def download_file(rel_path, dest):
    url = BASE_URL + urllib.parse.quote(rel_path, safe="/")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        content = resp.read()
    dest.write_bytes(content)


def main():
    manifest_entries = []
    X_list, y_list, load_list = [], [], []
    class_names = [c[0] for c in CLASSES]

    for class_name, class_id, files in CLASSES:
        for load_hp, rel_path in enumerate(files):
            local_name = f"{class_name}_L{load_hp}_{Path(rel_path).name}"
            dest = OUT_DIR / local_name
            if dest.exists() and dest.stat().st_size > 0:
                try:
                    key, sig = verify_mat(dest, rel_path)
                except Exception:
                    dest.unlink(missing_ok=True)
                    download_file(rel_path, dest)
                    key, sig = verify_mat(dest, rel_path)
            else:
                download_file(rel_path, dest)
                key, sig = verify_mat(dest, rel_path)

            digest = sha256_file(dest)
            manifest_entries.append({
                "class_id": class_id,
                "class_name": class_name,
                "load_hp": load_hp,
                "source_rel_path": rel_path,
                "local_file": local_name,
                "channel_key": key,
                "total_samples": int(len(sig)),
                "sliced_windows": WINDOWS_PER_FILE,
                "window_length": WINDOW_LEN,
                "sha256": digest,
            })

            windows = sig[:REQUIRED_SAMPLES].reshape(WINDOWS_PER_FILE, WINDOW_LEN).astype(np.float32)
            X_list.append(windows)
            y_list.append(np.full(WINDOWS_PER_FILE, class_id, dtype=np.int64))
            load_list.append(np.full(WINDOWS_PER_FILE, load_hp, dtype=np.int64))
            print(f"[{class_id}] {local_name}: key={key}, len={len(sig)}, sha256={digest[:12]}")

    X = np.vstack(X_list)
    y = np.concatenate(y_list)
    loads = np.concatenate(load_list)
    assert X.shape == (4000, 500) and y.shape == (4000,) and loads.shape == (4000,)
    assert np.isfinite(X).all()

    np.savez_compressed(OUT_DIR / "cwru_10class_500.npz", X=X, y=y, loads=loads, class_names=np.array(class_names))
    manifest = {
        "source_mirror": BASE_URL,
        "window_length": WINDOW_LEN,
        "windows_per_file": WINDOWS_PER_FILE,
        "sampling_rate_hz": 12000,
        "total_windows": int(len(X)),
        "class_names": class_names,
        "files": manifest_entries,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    min_len = min(e["total_samples"] for e in manifest_entries)
    print(f"Saved cwru_10class_500.npz shape={X.shape}, min_file_len={min_len}")


if __name__ == "__main__":
    main()
