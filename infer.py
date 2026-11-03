"""Final gunu: CPU + offline tahmin.

python infer.py --images <klasor> --out submission.csv [--model models/model.onnx] [--fast]

Klasor yapisi yarismadaki gibi: <klasor>/<sample_id>/CC.png ve MLO.png.
Eksik/bozuk gorunumde digerini iki kola verir ve uyari yazar; ikisi de yoksa sinif 1 yazar.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import onnxruntime as ort

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from preprocess import preprocess  # noqa: E402

CLASSES = [1, 2, 4, 5]


def load(path, size):
    try:
        im = preprocess(path, size).astype(np.float32) / 255
        return ((im - 0.5) / 0.25)[None, None]
    except Exception as e:
        print(f"UYARI: {path} okunamadi ({e})", flush=True)
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--model", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "model.onnx"))
    ap.add_argument("--fast", action="store_true", help="TTA kapali")
    a = ap.parse_args()

    cfg_path = os.path.join(os.path.dirname(a.model), "config.json")
    cfg = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {}
    size = tuple(cfg.get("size", (1024, 512)))
    mult = np.array(cfg.get("mult", [1, 1, 1, 1]), np.float32)

    sess = ort.InferenceSession(a.model, providers=["CPUExecutionProvider"])
    samples = sorted(d for d in os.listdir(a.images) if os.path.isdir(os.path.join(a.images, d)))
    print(f"{len(samples)} ornek, model {os.path.basename(a.model)}, boyut {size}, TTA {'kapali' if a.fast else 'acik'}")
    rows, t0 = [], time.time()
    for i, s in enumerate(samples, 1):
        d = os.path.join(a.images, s)
        find = lambda v: (glob.glob(os.path.join(d, f"{v}.*")) + glob.glob(os.path.join(d, f"*{v}*.png")) + [None])[0]
        cc_p, mlo_p = find("CC"), find("MLO")
        cc = load(cc_p, size) if cc_p else None
        mlo = load(mlo_p, size) if mlo_p else None
        if cc is None and mlo is None:
            print(f"UYARI: {s} icin goruntu yok, sinif 1 yaziliyor")
            rows.append((s, 1))
            continue
        if cc is None or mlo is None:
            print(f"UYARI: {s} tek gorunumle tahmin ediliyor")
            cc = mlo if cc is None else cc
            mlo = cc if mlo is None else mlo
        p = sess.run(None, {"cc": cc, "mlo": mlo})[0][0]
        if not a.fast:
            p = (p + sess.run(None, {"cc": cc[:, :, ::-1].copy(), "mlo": mlo[:, :, ::-1].copy()})[0][0]) / 2
        rows.append((s, CLASSES[int(np.argmax(p * mult))]))
        el = time.time() - t0
        print(f"\r{i}/{len(samples)}  {el:.0f} sn gecti, ~{el / i * (len(samples) - i):.0f} sn kaldi", end="", flush=True)
    with open(a.out, "w") as f:
        f.write("sample_id,birads\n")
        f.writelines(f"{s},{c}\n" for s, c in rows)
    print(f"\n{a.out} yazildi ({len(rows)} satir, {time.time() - t0:.0f} sn)")


if __name__ == "__main__":
    main()
