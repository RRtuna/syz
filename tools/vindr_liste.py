"""VinDr PNG klasorunden tahmin.py --liste icin CSV uretir (meme basina CC + MLO + etiket).

Kullanim:
  python vindr_liste.py --png <vindr_png_klasoru> --ann <breast-level_annotations.csv> --out vindr_liste.csv [--split test]
Sonra:
  python tahmin.py --liste vindr_liste.csv --out vindr_tahmin.csv
Cikti sutunlari: id, cc, mlo, sınıf  (yalniz BI-RADS 1/2/4/5, iki gorunumu de inmis memeler).
"""
import argparse
import os

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--png", required=True)
ap.add_argument("--ann", required=True)
ap.add_argument("--out", default="vindr_liste.csv")
ap.add_argument("--split", choices=["hepsi", "training", "test"], default="hepsi")
a = ap.parse_args()

pngs = {os.path.splitext(f)[0]: os.path.join(a.png, f) for f in os.listdir(a.png) if f.lower().endswith(".png")}
d = pd.read_csv(a.ann)
d["b"] = d["breast_birads"].astype(str).str.extract(r"(\d)")[0].astype(float)
d = d[d["view_position"].isin(["CC", "MLO"]) & d["image_id"].isin(pngs)]
if a.split != "hepsi":
    d = d[d["split"] == a.split]
rows = []
for (st, lat), g in d.groupby(["study_id", "laterality"]):
    b = g["b"].unique()
    if len(b) != 1 or b[0] not in (1, 2, 4, 5):
        continue
    cc, mlo = g[g.view_position == "CC"], g[g.view_position == "MLO"]
    if len(cc) == 0 or len(mlo) == 0:
        continue
    rows.append({"id": f"{st}_{lat}", "cc": pngs[cc.image_id.iloc[0]], "mlo": pngs[mlo.image_id.iloc[0]],
                 "sınıf": int(b[0])})
out = pd.DataFrame(rows)
out.to_csv(a.out, index=False, encoding="utf-8")
print(len(out), "meme", out["sınıf"].value_counts().sort_index().to_dict(), "->", a.out)
