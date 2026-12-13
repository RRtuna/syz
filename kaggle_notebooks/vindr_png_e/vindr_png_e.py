"""VinDr-Mammo (PhysioNet 10.13026/br2v-7517, Restricted Health Data License 1.5.0) -> 8-bit PNG.

Kaggle CPU kernel'i (internet acik). PhysioNet parolasi kodda/dosyada YOK: Kaggle Secret `PHYSIONET_PASS`
(kullanici tunaispir) ile okunur. DUA madde 3 geregi cikti yalniz tunaispir hesabinda ve PRIVATE kalir.

Secim: meme duzeyinde BI-RADS 2/4/5 olan tum memeler + en fazla N1 adet BI-RADS 1 meme (MSR'de 1 bol).
Her goruntu bellekte indirilir, mammomx_png ile ayni donusum (VOI LUT -> MONOCHROME1 ters -> uzun kenar 1536,
8-bit) uygulanir; DICOM diske yazilmaz. Kirpma/hizalama src/preprocess.py'de ortak yapilir.
Cikti: /kaggle/working/vindr/<image_id>.png + meta_vindr.csv (study_id, image_id, laterality, view, birads, ...)
"""
import io
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "pylibjpeg", "pylibjpeg-openjpeg", "pylibjpeg-libjpeg"], check=False)

import cv2
import numpy as np
import pandas as pd
import pydicom
from pydicom.pixel_data_handlers.util import apply_voi_lut

BASE = "https://physionet.org/files/vindr-mammo/1.0.0"
USER = "tunaispir"
OUT = "/kaggle/working/vindr"
LONG_SIDE = 1536
N1 = int(os.environ.get("N1", 1500))  # BI-RADS 1 meme siniri
PART = "B"  # parca kernel'lerinde (vindr_png_a/b/c) "A"/"B"/"C": is 3 paralel kernel'e bolunur (12 saat siniri)
BUDGET_H = 10.5  # Kaggle 12 saat siniri: bu sureden sonra yeni indirme baslatilmaz
T0 = time.time()
os.makedirs(OUT, exist_ok=True)
# devam turu: girdi olarak eklenen onceki vindr-png-* ciktilarinda zaten olan goruntuler atlanir (tekrar indirilmez)
import glob
EXISTING = {os.path.basename(p)[:-4] for p in glob.glob("/kaggle/input/**/vindr/*.png", recursive=True)}
print("onceki turlardan hazir PNG:", len(EXISTING), flush=True)


def password():
    from kaggle_secrets import UserSecretsClient
    return UserSecretsClient().get_secret("PHYSIONET_PASS")


# PhysioNet kendi talimatindaki gibi wget ile indirilir; parola ~/.netrc'de (0600, gecici, ciktiya girmez)
_netrc = os.path.expanduser("~/.netrc")
with open(_netrc, "w") as f:
    f.write(f"machine physionet.org login {USER} password {password()}\n")
os.chmod(_netrc, 0o600)
TMPD = "/tmp/vd"
os.makedirs(TMPD, exist_ok=True)


def get(path, tries=4):
    dst = f"{TMPD}/{path.replace('/', '_')}"
    for k in range(tries):
        r = subprocess.run(["wget", "-q", "-c", "--server-response", "-O", dst, f"{BASE}/{path}"],
                           capture_output=True, text=True)
        if r.returncode == 0:
            data = open(dst, "rb").read()
            os.remove(dst)
            return data
        codes = [l.split()[1] for l in r.stderr.splitlines() if l.strip().startswith("HTTP/")]
        if codes and codes[-1] in ("401", "403"):
            raise SystemExit(f"PhysioNet {codes[-1]}: parola/DUA kontrol et ({path})")
        print("tekrar", path, r.returncode, codes[-1:], flush=True)
        time.sleep(5 * (k + 1))
    raise RuntimeError(f"indirilemedi: {path}")


def to_png(ds):
    arr = ds.pixel_array
    try:
        img = apply_voi_lut(arr, ds).astype(np.float32)
    except Exception:
        img = arr.astype(np.float32)
    if "WindowCenter" not in ds and "VOILUTSequence" not in ds:
        lo, hi = np.percentile(img, (0.5, 99.5))
    else:
        lo, hi = img.min(), img.max()
    img = np.clip((img - lo) / (hi - lo + 1e-6), 0, 1)
    if ds.get("PhotometricInterpretation", "") == "MONOCHROME1":
        img = 1 - img
    h, w = img.shape
    s = LONG_SIDE / max(h, w)
    if s < 1:
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return (img * 255 + 0.5).astype(np.uint8)


def work(row):
    dst = f"{OUT}/{row.image_id}.png"
    if row.image_id in EXISTING:
        return row.image_id, "once"
    if os.path.exists(dst):
        return row.image_id, "var"
    if (time.time() - T0) / 3600 > BUDGET_H:
        return row.image_id, "sure"
    try:
        ds = pydicom.dcmread(io.BytesIO(get(f"images/{row.study_id}/{row.image_id}.dicom")), force=True)
        cv2.imwrite(dst, to_png(ds))
        return row.image_id, "ok"
    except SystemExit:
        raise
    except Exception as e:
        return row.image_id, f"hata {e!r}"


if __name__ == "__main__":
    for f in ("breast-level_annotations.csv", "finding_annotations.csv", "metadata.csv", "LICENSE.txt"):
        try:
            open(f"/kaggle/working/{f}", "wb").write(get(f))
        except Exception as e:
            print("atlandi", f, repr(e))
    bl = pd.read_csv("/kaggle/working/breast-level_annotations.csv")
    bl["birads"] = bl["breast_birads"].astype(str).str.extract(r"(\d)")[0].astype(float)
    print(bl["breast_birads"].value_counts().to_dict(), flush=True)
    # meme = (study, laterality); CC ve MLO ikisi de olmali
    g = bl.groupby(["study_id", "laterality"])
    ok = g["view_position"].agg(lambda v: {"CC", "MLO"} <= set(v)) & g["birads"].agg(lambda b: b.nunique() == 1)
    br = ok[ok].reset_index()[["study_id", "laterality"]].merge(
        bl.groupby(["study_id", "laterality"])["birads"].first().reset_index())
    br = br[br["birads"].isin([1, 2, 4, 5])]
    b1 = br[br["birads"] == 1].sample(min(N1, (br["birads"] == 1).sum()), random_state=0)
    sel = pd.concat([br[br["birads"].isin([5, 4, 2])], b1])  # once 5/4/2: sure biterse 1'ler kesilir
    b2 = sel[sel["birads"] == 2].sort_values(["study_id", "laterality"])
    half = b2["study_id"].drop_duplicates().iloc[len(b2["study_id"].unique()) // 2]  # ayni muayene ayni parcada
    if PART == "A":  # 4/5 + BI-RADS 2'nin ilk yarisi
        sel = pd.concat([sel[sel["birads"].isin([4, 5])], b2[b2["study_id"] < half]])
    elif PART == "B":  # BI-RADS 2'nin ikinci yarisi
        sel = b2[b2["study_id"] >= half]
    elif PART == "C":  # BI-RADS 1
        sel = b1
    print("secilen meme:", sel["birads"].value_counts().to_dict(), flush=True)
    rows = sel[["study_id", "laterality"]].merge(bl, on=["study_id", "laterality"])
    rows = rows[rows["view_position"].isin(["CC", "MLO"])]
    order = {5: 0, 4: 1, 2: 2, 1: 3}
    rows = rows.assign(o=rows["birads"].map(order)).sort_values(["o", "study_id"]).drop(columns="o")
    hazir = rows["image_id"].isin(EXISTING)
    print(f"bu parcada toplam {len(rows)} goruntu | onceki turlarda inmis {int(hazir.sum())} | "
          f"kalan (indirilecek) {int((~hazir).sum())}", flush=True)
    todo = rows[~hazir]
    st, n = {}, 0
    with ThreadPoolExecutor(16) as ex:
        futs = [ex.submit(work, r) for r in todo.itertuples()]
        for fu in as_completed(futs):
            iid, s = fu.result()
            st[iid] = s
            n += 1
            # her dosyada bir satir (kullanici istegi); her 200'de ozet
            print(f"{n}/{len(todo)} {iid} {s} | {(time.time() - T0) / 60:.1f} dk", flush=True)
            if n % 200 == 0:
                print("OZET", pd.Series(list(st.values())).str[:4].value_counts().to_dict(), flush=True)
    rows["status"] = rows["image_id"].map(st).fillna("once")
    rows["path"] = "vindr/" + rows["image_id"] + ".png"
    rows.to_csv(f"/kaggle/working/meta_vindr_{PART}.csv", index=False)
    done = rows[rows["status"].isin(["ok", "var", "once"])]
    full = done.groupby(["study_id", "laterality"])["view_position"].nunique().eq(2)
    print("bitti:", rows["status"].str[:4].value_counts().to_dict(), "| tam meme:", int(full.sum()),
          done.drop_duplicates(["study_id", "laterality"])["birads"].value_counts().to_dict())
