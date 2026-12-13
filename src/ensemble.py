"""v6+ kernel ciktilarindan ensemble secimi ve aday gonderim dosyasi (CPU).

v6/v7/v8 ayni holdout'u kullanir (olgu kimliginin md5 hash'i, ayni sizinti esigi). Her calisma klasorunde
holdout_probs*.csv (case, lat, birads, p1..p5) ve test_probs*.npy bulunur. Satirlar (case, lat) ile hizalanir.

Tum alt kumelerin olasilik ortalamasi, testteki gibi dengeli alt orneklerde (sinif basina esit) argmax ve
Sinkhorn ile olculur; en iyisi submission olarak yazilir. Ayni holdout'ta secim yapildigi icin en iyi skor
hafif iyimserdir (aday sayisi az tutulmali).

  python src/ensemble.py --run v6=K/v6 --run v7=K/v7:notta --out K/ens
  (ad=klasor[:tta|notta]; v7+ icin varsayilan, klasordeki config.json'daki tta bayragi)
"""
import argparse
import itertools
import json
import os

import numpy as np
import pandas as pd

from balance_eval import CLASSES, f1, hungarian, sinkhorn


def load(spec):
    name, rest = spec.split("=", 1)
    d, _, sfx = rest.partition(":")
    if not sfx and os.path.exists(f"{d}/config.json") and "tta" in json.load(open(f"{d}/config.json")):
        sfx = "tta" if json.load(open(f"{d}/config.json"))["tta"] else "notta"
    tag = f"_{sfx}" if sfx else ""
    h = pd.read_csv(f"{d}/holdout_probs{tag}.csv", dtype={"case": str})
    tp = f"{d}/test_probs{tag}.npy"  # NO_COMP kernel'lerinde (yarisma verisi yok) test olasiligi yok
    t = np.load(tp) if os.path.exists(tp) else None
    return name + (f":{sfx}" if sfx else ""), h, t


def balanced(y, p, reps, seed=0):
    rng = np.random.default_rng(seed)
    idx = [np.where(y == k)[0] for k in range(4)]
    m = min(len(i) for i in idx)
    if m == 0:  # holdout'ta olmayan sinif (yalniz duman testinde): dengesiz tum holdout'ta olc
        return {"argmax": f1(y, p.argmax(1)), "sinkhorn": f1(y, sinkhorn(p).argmax(1)), "hungarian": f1(y, hungarian(p))}
    r = {"argmax": [], "sinkhorn": [], "hungarian": []}
    for _ in range(reps):
        s = np.concatenate([rng.choice(i, m, replace=False) for i in idx])
        r["argmax"].append(f1(y[s], p[s].argmax(1)))
        r["sinkhorn"].append(f1(y[s], sinkhorn(p[s]).argmax(1)))
        r["hungarian"].append(f1(y[s], hungarian(p[s])))
    return {k: float(np.mean(v)) for k, v in r.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sample_ids", help="test sample_id sirasi icin sample_submission.csv (yoksa sample_0000..)")
    a = ap.parse_args()
    runs = [load(s) for s in a.run]
    key = ["case", "lat"]
    base = runs[0][1][key + ["birads"]]
    for name, h, _ in runs[1:]:
        assert len(h) == len(base) and set(map(tuple, h[key].values)) == set(map(tuple, base[key].values)), \
            f"{name}: holdout farkli"
    y = base["birads"].map(CLASSES.index).values
    P = {name: base[key].merge(h, on=key, how="left")[[f"p{c}" for c in CLASSES]].values for name, h, _ in runs}
    T = {name: t for name, _, t in runs}
    print("holdout meme:", len(base), base["birads"].value_counts().sort_index().to_dict())
    rows = []
    for k in range(1, len(runs) + 1):
        for combo in itertools.combinations(P, k):
            p = np.mean([P[c] for c in combo], 0)
            r = balanced(y, p, a.reps)
            rows.append(dict(combo="+".join(combo), holdout_f1=f1(y, p.argmax(1)), **r))
    res = pd.DataFrame(rows).sort_values("sinkhorn", ascending=False)
    print(res.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    best = res.iloc[0]
    combo = best["combo"].split("+")
    if any(T[c] is None for c in combo):
        res.to_csv(f"{a.out}/ensemble_results.csv", index=False) if os.makedirs(a.out, exist_ok=True) is None else None
        print("secilen:", best["combo"], "| test olasiligi eksik (NO_COMP) -> submission yazilmadi")
        raise SystemExit
    pt = np.mean([T[c] for c in combo], 0)
    ids = (pd.read_csv(a.sample_ids)["sample_id"].tolist() if a.sample_ids
           else [f"sample_{i:04d}" for i in range(len(pt))])
    os.makedirs(a.out, exist_ok=True)
    pred = sinkhorn(pt).argmax(1)
    pd.DataFrame(dict(sample_id=ids, birads=[CLASSES[i] for i in pred])).to_csv(f"{a.out}/submission.csv", index=False)
    np.save(f"{a.out}/test_probs.npy", pt)
    res.to_csv(f"{a.out}/ensemble_results.csv", index=False)
    print("secilen:", best["combo"], "| test dagilimi:", np.bincount(pred, minlength=4).tolist(),
          "->", f"{a.out}/submission.csv")
