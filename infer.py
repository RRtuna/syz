"""Final gunu: CPU + offline tahmin.

python infer.py --images <klasor> --out submission.csv [--model a/model.onnx --model b/model.onnx ...] [--fast] [--denge ...]

Model verilmezse models/*/model.onnx (her klasorde config.json) ensemble olarak kullanilir. INT8 KULLANMA: v6'da
FP32'ye gore 0,2'ye varan olasilik farki (5 Kasim); FP32+TTA kernel ciktisiyla 6e-4 farkla eslesiyor.

Klasor yapisi yarismadaki gibi: <klasor>/<sample_id>/CC.png ve MLO.png.
Eksik/bozuk gorunumde digerini iki kola verir ve uyari yazar; ikisi de yoksa sinif 1 yazar.

Sinif dengeleme (varsayilan, >=100 ornekte): yarisma testi sinif basina esit oldugu icin olasiliklar her sinifin
toplam olasiligi esit olacak sekilde olceklenir (Sinkhorn). v3/v4 holdout'unun dengeli alt orneklerinde
argmax'tan iyi, holdout'a uydurulmus carpanlardan belirgin iyi (src/balance_eval.py). Dengeleme acikken
config.json'daki carpan (mult) etkisizdir: sinif bazli olcek zaten yeniden kestirilir.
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
MIN_BALANCE = 100


def sinkhorn(p, iters=100):
    w, n = np.ones(p.shape[1]), len(p) / p.shape[1]
    for _ in range(iters):
        q = p * w
        q /= q.sum(1, keepdims=True)
        w *= n / q.sum(0)
    q = p * w
    return q / q.sum(1, keepdims=True)


def load(path, size, mean=0.5, std=0.25):
    try:
        im = preprocess(path, size).astype(np.float32) / 255
        return ((im - mean) / std)[None, None]
    except Exception as e:
        print(f"UYARI: {path} okunamadi ({e})", flush=True)
        return None


def run_model(model_path, images, samples, fast):
    """Tek model: ornek basina olasilik (None: goruntu yok). config.json model ile ayni klasorde."""
    cfg_path = os.path.join(os.path.dirname(model_path), "config.json")
    cfg = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {}
    size = tuple(cfg.get("size", (1024, 512)))
    norm = (cfg.get("mean", 0.5), cfg.get("std", 0.25))  # v6+ (Mammo-CLIP) config.json'a yazar
    use_tta = not fast and cfg.get("tta", True)  # v7+ config.json holdout'ta iyi olani yazar
    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    print(f"model {model_path}: boyut {size}, TTA {'acik' if use_tta else 'kapali'}")
    out, t0 = [], time.time()
    for i, s in enumerate(samples, 1):
        d = os.path.join(images, s)
        find = lambda v: (glob.glob(os.path.join(d, f"{v}.*")) + glob.glob(os.path.join(d, f"*{v}*.png")) + [None])[0]
        cc_p, mlo_p = find("CC"), find("MLO")
        cc = load(cc_p, size, *norm) if cc_p else None
        mlo = load(mlo_p, size, *norm) if mlo_p else None
        if cc is None and mlo is None:
            print(f"UYARI: {s} icin goruntu yok, sinif 1 yaziliyor")
            out.append(None)
            continue
        if cc is None or mlo is None:
            print(f"UYARI: {s} tek gorunumle tahmin ediliyor")
            cc = mlo if cc is None else cc
            mlo = cc if mlo is None else mlo
        p = sess.run(None, {"cc": cc, "mlo": mlo})[0][0]
        if use_tta:  # egitimdeki flip(2) ile ayni: dikey cevirme
            p = (p + sess.run(None, {"cc": cc[:, :, ::-1].copy(), "mlo": mlo[:, :, ::-1].copy()})[0][0]) / 2
        out.append(p)
        el = time.time() - t0
        print(f"\r{i}/{len(samples)}  {el:.0f} sn gecti, ~{el / i * (len(samples) - i):.0f} sn kaldi", end="", flush=True)
    print()
    return out, np.array(cfg.get("mult", [1, 1, 1, 1]), np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--model", action="append",
                    help="birden cok verilirse ensemble (olasilik ortalamasi); varsayilan models/*/model.onnx")
    ap.add_argument("--fast", action="store_true", help="TTA kapali")
    ap.add_argument("--denge", choices=["otomatik", "evet", "hayir"], default="otomatik",
                    help=f"sinif dengeleme; otomatik: >={MIN_BALANCE} ornekte acik")
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    models = a.model or sorted(glob.glob(os.path.join(here, "models", "*", "model.onnx"))) or \
        [os.path.join(here, "models", "model.onnx")]
    samples = sorted(d for d in os.listdir(a.images) if os.path.isdir(os.path.join(a.images, d)))
    print(f"{len(samples)} ornek, {len(models)} model")
    t0 = time.time()
    per = [run_model(m, a.images, samples, a.fast) for m in models]
    mult = per[0][1] if len(per) == 1 else np.ones(4, np.float32)
    rows = []
    for i, s in enumerate(samples):
        ps = [o[i] for o, _ in per if o[i] is not None]
        rows.append((s, np.mean(ps, 0) if ps else None))
    ok = [i for i, (_, p) in enumerate(rows) if p is not None]
    P = np.stack([rows[i][1] for i in ok]) if ok else np.zeros((0, 4), np.float32)
    bal = len(ok) > 0 and (a.denge == "evet" or (a.denge == "otomatik" and len(ok) >= MIN_BALANCE))
    pred = (sinkhorn(P) if bal else P * mult).argmax(1)
    labels = {i: CLASSES[int(k)] for i, k in zip(ok, pred)}
    print(f"sinif dengeleme: {'acik' if bal else 'kapali (carpan ' + str(mult.round(2).tolist()) + ')'}")
    with open(a.out, "w") as f:
        f.write("sample_id,birads\n")
        f.writelines(f"{s},{labels.get(i, 1)}\n" for i, (s, _) in enumerate(rows))
    np.save(os.path.splitext(a.out)[0] + "_probs.npy", P)
    print(f"{a.out} yazildi ({len(rows)} satir, {time.time() - t0:.0f} sn)")


if __name__ == "__main__":
    main()
