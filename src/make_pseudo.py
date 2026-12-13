"""Ensemble test olasiliklarindan pseudo-label secimi (CPU).

Test sinif basina 200'er dengeli -> once Sinkhorn ile dengelenir, her ornek argmax sinifina atanir,
her siniftan Sinkhorn guveni en yuksek `--per_class` ornek secilir (sinif dengeli, en guvenilirler).
Cikti: sample_id,birads,conf,p1,p2,p4,p5 (p = Sinkhorn sonrasi). Etiket goruntu disindan GELMEZ:
yalniz modelin kendi tahmini (sizinti kurali 1'e uygun).

  python src/make_pseudo.py --probs K/ens/test_probs.npy --sample_ids K/comp/sample_submission.csv \
      --per_class 150 --out kaggle_notebooks/train_v11/pseudo.csv
"""
import argparse

import numpy as np
import pandas as pd

from balance_eval import CLASSES, sinkhorn

ap = argparse.ArgumentParser()
ap.add_argument("--probs", required=True)
ap.add_argument("--sample_ids", required=True)
ap.add_argument("--per_class", type=int, default=150)
ap.add_argument("--out", required=True)
a = ap.parse_args()
p = sinkhorn(np.load(a.probs))
ids = pd.read_csv(a.sample_ids)["sample_id"].tolist()
assert len(ids) == len(p)
d = pd.DataFrame(p, columns=[f"p{c}" for c in CLASSES])
d.insert(0, "sample_id", ids)
d.insert(1, "birads", [CLASSES[i] for i in p.argmax(1)])
d.insert(2, "conf", p.max(1))
sel = pd.concat([g.nlargest(a.per_class, "conf") for _, g in d.groupby("birads")])
print("atanan:", d["birads"].value_counts().sort_index().to_dict(), "| secilen:",
      sel["birads"].value_counts().sort_index().to_dict(),
      "| guven esigi (sinif basi min):", sel.groupby("birads")["conf"].min().round(3).to_dict())
sel.sort_values("sample_id").to_csv(a.out, index=False, float_format="%.4f")
