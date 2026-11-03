"""MammosighTR (acikveri.saglik.gov.tr, Saglik Bakanligi) egitim seti -> 8-bit PNG.

Kaggle notebook'unda (internet acik, CPU) calisir. Bolunmus zip parcalari
(.zip.001, .002, ...) sirayla HTTP'den akis halinde birlestirilir ve stream-unzip ile
diske yazmadan acilir. Her DICOM bellekte PNG'ye cevrilir. 134 GB'lik set diske sigmaz.

Yalnizca ince etiketi 1/2/4/5 olan olgular cevrilir (BI-RADS 0 atlanir).
Donusum mammomx_png.py ile ayni: VOI LUT -> MONOCHROME1 ise ters -> uzun kenar 1536 -> 8-bit.
Cikti: /kaggle/working/msr/<case>_<LCC|LMLO|RCC|RMLO>.png + meta_msr_<set>.csv

Etiket notu: Etiket OLGU (hasta) duzeyinde. 4/5 olgularda bulgunun hangi memede oldugu
QUADRANT sutunlarindan cikarilir; meme duzeyi etiket egitim tarafinda kurulur.
"""
import glob
import io
import os
import subprocess
import sys
import threading
import time
import zipfile
from multiprocessing import Pool

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "stream-unzip"], check=False)

import cv2
import numpy as np
import pandas as pd
import pydicom
import requests
from pydicom.pixel_data_handlers.util import apply_voi_lut
from stream_unzip import stream_unzip

SET = "EGITIM_2"  # kernel-metadata'ya gore degistirilir: EGITIM_1 / EGITIM_2
BASE = "https://acikveri.saglik.gov.tr/Document/Download/"
# Parca numarasi sirasina gore Download id'leri (sayfadaki id'ler sirali degil)
PARTS = {
    "EGITIM_1": (list(range(302, 311)) + [312, 313, 314, 391] + list(range(316, 332)) + [390]
                 + list(range(333, 350)) + [357, 351, 358, 353, 355, 356]),
    "EGITIM_2": (list(range(395, 415)) + [421] + list(range(416, 421)) + list(range(422, 459))
                 + [486] + list(range(460, 482)) + [483, 484, 485]),
}
EXPECTED = {"EGITIM_1": 53, "EGITIM_2": 89}
OUT = "/kaggle/working/msr"
LONG_SIDE = 1536
os.makedirs(OUT, exist_ok=True)


def labels():
    z = requests.get(BASE + "301", timeout=300).content
    zipfile.ZipFile(io.BytesIO(z)).extractall("/tmp/bilgi")
    f = glob.glob(f"/tmp/bilgi/**/*TRAIN{SET[-1]}*.xlsx", recursive=True)[0]
    d = pd.read_excel(f)
    d.columns = ["case", "birads_group", "density", "quad_R", "quad_L", "birads"]
    d["birads"] = d["birads"].str.extract(r"(\d)").astype(int)
    d["case"] = d["case"].astype(str)
    return d


def part_stream(pid):
    """Bir parcayi indirir; baglanti koparsa bastan alip okunmus kismi atlar."""
    done = 0
    for attempt in range(6):
        try:
            with requests.get(BASE + str(pid), stream=True, timeout=120) as r:
                r.raise_for_status()
                skip = done
                for chunk in r.iter_content(1 << 22):
                    if skip:
                        if len(chunk) <= skip:
                            skip -= len(chunk)
                            continue
                        chunk, skip = chunk[skip:], 0
                    done += len(chunk)
                    yield chunk
            return
        except Exception as e:
            print(f"parca {pid} kesildi ({done / 1e6:.0f} MB), tekrar {attempt + 1}: {e!r}", flush=True)
            time.sleep(10)
    raise RuntimeError(f"parca {pid} indirilemedi")


def all_parts():
    t0, total = time.time(), 0
    for i, pid in enumerate(PARTS[SET], 1):
        for c in part_stream(pid):
            total += len(c)
            yield c
        print(f"parca {i}/{len(PARTS[SET])} bitti, {total / 1e9:.1f} GB, "
              f"{total / 1e6 / (time.time() - t0):.1f} MB/s", flush=True)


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


def convert(args):
    case, view, data = args
    try:
        ds = pydicom.dcmread(io.BytesIO(data), force=True)
        cv2.imwrite(f"{OUT}/{case}_{view}.png", to_png(ds))
        return dict(case=case, view_code=view, photometric=str(ds.get("PhotometricInterpretation", "")),
                    bits=int(ds.get("BitsStored", 0)), manufacturer=str(ds.get("Manufacturer", "")),
                    rows=int(ds.Rows), cols=int(ds.Columns))
    except Exception as e:
        print("HATA", case, view, repr(e), flush=True)
        return None


if __name__ == "__main__":
    assert len(PARTS[SET]) == EXPECTED[SET], len(PARTS[SET])
    lab = labels()
    keep = set(lab.loc[lab["birads"].isin([1, 2, 4, 5]), "case"])
    print(SET, "etiketli olgu:", len(lab), "cevrilecek (1/2/4/5):", len(keep), flush=True)

    rows, gate = [], threading.BoundedSemaphore(24)  # bellekte en fazla 24 DICOM bekler

    def done(r):
        gate.release()
        if r:
            rows.append(r)

    with Pool(os.cpu_count()) as pool:
        for name, _, it in stream_unzip(all_parts(), chunk_size=1 << 22):
            parts = name.decode("utf-8", "replace").split("/")
            if not name.lower().endswith(b".dcm") or len(parts) < 3 or parts[-2] not in keep:
                for _ in it:  # atlanan girdinin verisi yine de tuketilmeli
                    pass
                continue
            data = b"".join(it)
            gate.acquire()
            pool.apply_async(convert, ((parts[-2], parts[-1][:-4].upper(), data),), callback=done)
        pool.close()
        pool.join()

    m = pd.DataFrame(rows)
    m["laterality"] = m["view_code"].str[0]
    m["view"] = m["view_code"].str[1:]
    m = m.merge(lab, on="case", how="left")
    m["source"] = "msr"
    m["set"] = SET
    m["path"] = "msr/" + m["case"] + "_" + m["view_code"] + ".png"
    m.to_csv(f"/kaggle/working/meta_msr_{SET.lower()}.csv", index=False)
    print(m.drop_duplicates("case")["birads"].value_counts())
    print("PNG:", len(m), "olgu:", m["case"].nunique(), "uretici:", m["manufacturer"].value_counts().to_dict())
