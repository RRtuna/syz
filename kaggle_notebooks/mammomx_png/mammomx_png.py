"""Mammo-MX (Zenodo 10.5281/zenodo.17740027, CC BY 4.0) -> 8-bit PNG.

Kaggle notebook'unda (internet acik, CPU) calisir. Her zip /tmp'ye indirilir,
icindeki DICOM'lar bellekte okunup PNG'ye cevrilir, zip silinir.
Cikti: /kaggle/working/mammomx/<ImageID>.png + meta_mammomx.csv

Donusum: VOI LUT (yoksa 0.5-99.5 yuzdelik) -> MONOCHROME1 ise ters cevir ->
uzun kenar 1536 px -> 8-bit. Kirpma / lateralite hizalama burada YAPILMAZ;
o is src/preprocess.py'de tum kaynaklar icin ortak yapilir.
"""
import io
import os
import subprocess
import sys
import zipfile
from multiprocessing import Pool

subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "pylibjpeg", "pylibjpeg-openjpeg", "pylibjpeg-libjpeg"], check=False)

import cv2
import numpy as np
import pandas as pd
import pydicom
import requests
from pydicom.pixel_data_handlers.util import apply_voi_lut

REC = "https://zenodo.org/api/records/17740027/files"
ZIPS = ["B5.zip", "B4.zip", "B1.zip", "B2_Part_VII_of_VII.zip"]
OUT = "/kaggle/working/mammomx"
TMP = "/tmp/mmx"
LONG_SIDE = 1536
os.makedirs(OUT, exist_ok=True)
os.makedirs(TMP, exist_ok=True)


def download(name):
    dst = f"{TMP}/{name}"
    with requests.get(f"{REC}/{name}/content", stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(dst, "wb") as f:
            for chunk in r.iter_content(1 << 22):
                f.write(chunk)
    return dst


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


def work(args):
    zpath, members = args
    rows = []
    with zipfile.ZipFile(zpath) as zf:
        for m in members:
            stem = os.path.basename(m).removesuffix(".dcm")
            dst = f"{OUT}/{stem}.png"
            try:
                ds = pydicom.dcmread(io.BytesIO(zf.read(m)), force=True)
                if not os.path.exists(dst):
                    cv2.imwrite(dst, to_png(ds))
                rows.append(dict(ImageID=stem, zip_member=m,
                                 dcm_patient_id=str(ds.get("PatientID", "")),
                                 dcm_study_uid=str(ds.get("StudyInstanceUID", "")),
                                 photometric=str(ds.get("PhotometricInterpretation", "")),
                                 bits=int(ds.get("BitsStored", 0))))
            except Exception as e:
                print("HATA", m, repr(e), flush=True)
    return rows


if __name__ == "__main__":
    meta = pd.read_csv(f"{REC}/Metadata.csv/content")
    all_rows = []
    for name in ZIPS:
        print("indiriliyor", name, flush=True)
        zpath = download(name)
        with zipfile.ZipFile(zpath) as zf:
            # zip icindeki DICOM'larin uzantisi yok (ör. B5/000000_R_MLO_B5_D2)
            members = [m for m in zf.namelist() if not m.endswith("/")]
        print(name, len(members), "DICOM; ornek:", members[:3], flush=True)
        chunks = [(zpath, members[i::8]) for i in range(8)]
        with Pool(os.cpu_count()) as pool:
            for rows in pool.imap_unordered(work, chunks):
                all_rows += rows
        os.remove(zpath)
        print(name, "bitti, toplam PNG:", len(os.listdir(OUT)), flush=True)

    conv = pd.DataFrame(all_rows)
    out = conv.merge(meta, on="ImageID", how="left")
    out["path"] = "mammomx/" + out["ImageID"] + ".png"
    out.to_csv("/kaggle/working/meta_mammomx.csv", index=False)
    print(out["BIRADS"].value_counts(dropna=False))
    print("benzersiz DICOM PatientID:", out["dcm_patient_id"].nunique(),
          "StudyUID:", out["dcm_study_uid"].nunique())
