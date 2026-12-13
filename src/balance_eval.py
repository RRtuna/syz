"""Holdout olasiliklariyla son islem yontemlerini dengeli alt orneklerde karsilastir (CPU, GPU gerekmez).

Yarisma testi sinif basina 200 (dengeli). Holdout dengesiz; bu yuzden holdout'tan her sinifa esit sayida
ornek cekilip (tekrarli alt ornekleme) su yontemler olculur:
  argmax    : olduğu gibi
  carpan    : holdout'un BIR yarisinda koordinat aramasiyla carpan, OBUR yarida degerlendirme (egitimdeki gibi)
  sinkhorn  : her sinifin toplam olasiligini esitle (BIRADS_model_0684 tahmin.py balance())
  hungarian : her sinifa tam n/4 ornek atayan en olasi atama (linear_sum_assignment, -log p)

Kullanim:
  python src/balance_eval.py --meta K/meta --run v3=K/v3 --run v4=K/v4 [--test]
Her --run klasorunde holdout_probs.npy (+ leak_report.csv, test_probs.npy) bulunur. v3/v4 holdout'u ayni
(seed 42 rng.choice); etiketler train_v4/train.py'deki mantikla yeniden kurulur ve kurulum, result.json'daki
holdout_f1 ile birebir dogrulanir.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import f1_score

CLASSES = [1, 2, 4, 5]


def breast_rows(cases):  # train_v4/train.py ile ayni
    rows = []
    for c in cases.itertuples():
        side = ("R" if isinstance(c.quad_R, str) else "") + ("L" if isinstance(c.quad_L, str) else "")
        if c.birads == 1:
            sel = {"L": 1.0, "R": 1.0}
        elif c.birads == 2:
            sel = {s: 1.0 for s in side} if side else {"L": 0.5, "R": 0.5}
        else:
            sel = {s: 1.0 for s in side}
        for s, w in sel.items():
            rows.append(dict(case=c.case, lat=s, birads=c.birads, w=w))
    return pd.DataFrame(rows)


def holdout_v4(meta_dir, leak_csv, frac=0.1, seed=42, leak_cos=0.97):
    metas = sorted(glob.glob(f"{meta_dir}/meta_msr_*.csv"))
    img = pd.concat([pd.read_csv(m, dtype={"case": str}) for m in metas], ignore_index=True)
    cases = img.drop_duplicates("case")[["case", "birads", "quad_R", "quad_L"]]
    br = breast_rows(cases)
    have = set(img["case"] + "_" + img["view_code"])
    br = br[br.apply(lambda r: f"{r.case}_{r.lat}CC" in have and f"{r.case}_{r.lat}MLO" in have, axis=1)]
    leak = pd.read_csv(leak_csv)
    leak_cases = set(leak.loc[leak["cos"] >= leak_cos, "ext"].map(lambda k: k.split("_")[0]))
    br = br[~br["case"].isin(leak_cases)]
    ucases = np.array(sorted(br["case"].unique()))
    ho = set(np.random.default_rng(seed).choice(ucases, int(len(ucases) * frac), replace=False))
    return br[br["case"].isin(ho)].reset_index(drop=True)


def f1(y, pred):
    return f1_score(y, pred, labels=range(4), average="macro", zero_division=0)


def fit_mult(y, p):  # train_v4/train.py ile ayni koordinat aramasi
    mult = np.ones(4)
    for _ in range(3):
        for k in range(4):
            cand = [(f1(y, (p * np.r_[mult[:k], m, mult[k + 1:]]).argmax(1)), m) for m in np.exp(np.linspace(-1.5, 1.5, 31))]
            mult[k] = max(cand)[1]
    return mult


def sinkhorn(p, iters=100):
    w, n = np.ones(p.shape[1]), len(p) / p.shape[1]
    for _ in range(iters):
        q = p * w
        q /= q.sum(1, keepdims=True)
        w *= n / q.sum(0)
    q = p * w
    return q / q.sum(1, keepdims=True)


def hungarian(p):
    n, k = p.shape
    slots = np.repeat(np.arange(k), int(np.ceil(n / k)))
    cost = -np.log(np.clip(p, 1e-9, 1))[:, slots]
    r, c = linear_sum_assignment(cost)
    out = np.empty(n, int)
    out[r] = slots[c]
    return out


def evaluate(y, p, reps=300, seed=0):
    rng = np.random.default_rng(seed)
    idx = [np.where(y == k)[0] for k in range(4)]
    m = min(len(i) for i in idx)
    res = {k: [] for k in ("argmax", "carpan", "sinkhorn", "hungarian")}
    for _ in range(reps):
        # carpan: holdout'u ikiye bol (olgu karisimi onemsiz, satir bazli), A'da uydur, B'nin dengeli alt orneginde olc
        perm = rng.permutation(len(y))
        a, b = perm[: len(y) // 2], perm[len(y) // 2:]
        mult = fit_mult(y[a], p[a])
        bi = [np.intersect1d(b, i) for i in idx]
        mb = min(len(i) for i in bi)
        s = np.concatenate([rng.choice(i, mb, replace=False) for i in bi])
        res["carpan"].append(f1(y[s], (p[s] * mult).argmax(1)))
        s = np.concatenate([rng.choice(i, m, replace=False) for i in idx])
        res["argmax"].append(f1(y[s], p[s].argmax(1)))
        res["sinkhorn"].append(f1(y[s], sinkhorn(p[s]).argmax(1)))
        res["hungarian"].append(f1(y[s], hungarian(p[s])))
    return {k: (float(np.mean(v)), float(np.std(v))) for k, v in res.items()}, m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True)
    ap.add_argument("--run", action="append", required=True, help="ad=klasor")
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--test", action="store_true", help="test tahmin dagilimlarini da yaz")
    a = ap.parse_args()
    runs = dict(r.split("=", 1) for r in a.run)
    first = next(iter(runs.values()))
    va = holdout_v4(a.meta, f"{first}/leak_report.csv")
    y = va["birads"].map(CLASSES.index).values
    print("holdout meme:", len(va), "sinif:", va["birads"].value_counts().sort_index().to_dict())
    P, T = {}, {}
    for name, d in runs.items():
        P[name] = np.load(f"{d}/holdout_probs.npy")
        assert len(P[name]) == len(va), (name, len(P[name]), len(va))
        ref = json.load(open(f"{d}/result.json"))["holdout_f1"]
        got = f1(y, P[name].argmax(1))
        print(f"{name}: kurulum dogrulama F1 {got:.4f} (result.json {ref:.4f})", "OK" if abs(got - ref) < 1e-6 else "UYUSMUYOR")
        if os.path.exists(f"{d}/test_probs.npy"):
            T[name] = np.load(f"{d}/test_probs.npy")
    if len(P) > 1:
        P["+".join(P)] = np.mean(list(P.values()), 0)
        if len(T) == len(runs):
            T["+".join(T)] = np.mean(list(T.values()), 0)
    print(f"\ndengeli alt ornek ({a.reps} tekrar), Macro F1 ortalama ± std:")
    for name, p in P.items():
        r, m = evaluate(y, p, a.reps)
        print(f"  {name:8s} (sinif basi {m}): " + "  ".join(f"{k} {mu:.4f}±{sd:.3f}" for k, (mu, sd) in r.items()))
    if a.test:
        print("\ntest tahmin dagilimi (1/2/4/5):")
        for name, t in T.items():
            d = lambda pred: np.bincount(pred, minlength=4).tolist()
            print(f"  {name:8s} argmax {d(t.argmax(1))}  sinkhorn {d(sinkhorn(t).argmax(1))}  hungarian {d(hungarian(t))}")
