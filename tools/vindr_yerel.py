"""VinDr-Mammo -> PNG, KENDI BILGISAYARINDA (Kaggle secret sorunu olmadan).

Kurulum (bir kez):
  pip install pydicom pylibjpeg pylibjpeg-openjpeg pylibjpeg-libjpeg opencv-python-headless pandas numpy kaggle
  Indirme araci: Windows 10/11'de hazir gelen curl.exe kullanilir (ek kurulum gerekmez). wget.exe'yi
  script'in yanina koyarsan o kullanilir. Mac/Linux: curl hazir.
Calistirma:
  python vindr_yerel.py            (parolani sorar; ekrana/dosyaya yazilmaz)
Yarida kalirsa ayni komutu tekrar calistir: inmis PNG'leri atlar, kalanlari indirir.
Bitince (ya da ara ara) Kaggle'a private dataset olarak yukle:
  python vindr_yerel.py --yukle    (kaggle.json ya da KAGGLE_API_TOKEN gerekir)

Secim (Kaggle kernel'iyle ayni): tum BI-RADS 2/4/5 memeler + 1500 BI-RADS 1 meme (random_state=0), CC+MLO.
Donusum: VOI LUT -> MONOCHROME1 ters -> uzun kenar 1536 -> 8-bit PNG (mammomx_png ile ayni).
DUA geregi: dataset PRIVATE kalir, kimseyle paylasilmaz.
"""
import argparse
import getpass
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2
import numpy as np
import pandas as pd
import pydicom
from pydicom.pixel_data_handlers.util import apply_voi_lut

BASE = "https://physionet.org/files/vindr-mammo/1.0.0"
USER = "tunaispir"
ROOT = os.path.abspath("vindr_dataset")
OUT = os.path.join(ROOT, "vindr")
LONG_SIDE = 1536
N1 = 1500
THREADS = 8


HERE = os.path.dirname(os.path.abspath(__file__))


def find_tool():
    """Once script klasorundeki wget.exe, sonra PATH'teki wget, yoksa Windows 10+ ile gelen curl.exe."""
    for c in (os.path.join(HERE, "wget.exe"), shutil.which("wget"), shutil.which("curl.exe") or shutil.which("curl")):
        if c and os.path.exists(c):
            return c
    return None


TOOL = None


def wget(path, dst, pw):
    url = f"{BASE}/{path}"
    if "curl" in os.path.basename(TOOL).lower():
        r = subprocess.run([TOOL, "-sS", "-L", "--fail", "--retry", "3", "-u", f"{USER}:{pw}", "-o", dst,
                            "-w", "%{http_code}", url], capture_output=True, text=True)
        code = r.stdout.strip()[-3:]
    else:
        r = subprocess.run([TOOL, "-q", "-c", "--server-response", f"--user={USER}", f"--password={pw}",
                            "-O", dst, url], capture_output=True, text=True)
        codes = [l.split()[1] for l in r.stderr.splitlines() if l.strip().startswith("HTTP/")]
        code = codes[-1] if codes else ""
    if r.returncode != 0:
        if code in ("401", "403"):
            sys.exit(f"PhysioNet {code}: kullanici adi/parola ya da DUA sorunu ({path})")
        raise RuntimeError(f"{os.path.basename(TOOL)} {r.returncode} {code} {path}")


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


def one(row, pw, tmp):
    dst = os.path.join(OUT, f"{row.image_id}.png")
    if os.path.exists(dst):
        return "var"
    dcm = os.path.join(tmp, f"{row.image_id}.dicom")
    for k in range(4):
        try:
            wget(f"images/{row.study_id}/{row.image_id}.dicom", dcm, pw)
            img = to_png(pydicom.dcmread(dcm, force=True))
            cv2.imwrite(dst + ".tmp.png", img)
            os.replace(dst + ".tmp.png", dst)  # yarim dosya kalmaz
            return "ok"
        except SystemExit:
            raise
        except Exception as e:
            err = repr(e)
            time.sleep(5 * (k + 1))
        finally:
            if os.path.exists(dcm):
                os.remove(dcm)
    return f"hata {err}"


def select(bl):
    bl["birads"] = bl["breast_birads"].astype(str).str.extract(r"(\d)")[0].astype(float)
    g = bl.groupby(["study_id", "laterality"])
    ok = g["view_position"].agg(lambda v: {"CC", "MLO"} <= set(v)) & g["birads"].agg(lambda b: b.nunique() == 1)
    br = ok[ok].reset_index()[["study_id", "laterality"]].merge(
        bl.groupby(["study_id", "laterality"])["birads"].first().reset_index())
    br = br[br["birads"].isin([1, 2, 4, 5])]
    b1 = br[br["birads"] == 1].sample(min(N1, (br["birads"] == 1).sum()), random_state=0) if N1 > 0 else br.iloc[:0]
    sel = pd.concat([br[br["birads"].isin([5, 4, 2])], b1])
    rows = sel[["study_id", "laterality"]].merge(bl, on=["study_id", "laterality"])
    rows = rows[rows["view_position"].isin(["CC", "MLO"])]
    order = {5: 0, 4: 1, 2: 2, 1: 3}
    return rows.assign(o=rows["birads"].map(order)).sort_values(["o", "study_id"]).drop(columns="o")


def upload():
    """Su ana kadar TAMAMLANAN PNG'leri (yari yazilanlar .tmp.png haric) hazirlik klasorune baglayip Kaggle'a yukler.
    Indirme baska pencerede surerken de calistirilabilir. Ilk sefer 'create' (PRIVATE), sonrakiler 'version'."""
    stage = os.path.join(ROOT, "_yukle")
    shutil.rmtree(stage, ignore_errors=True)
    os.makedirs(os.path.join(stage, "vindr"))
    n = 0
    for f in os.listdir(OUT):
        if f.endswith(".png") and not f.endswith(".tmp.png"):
            src, dst = os.path.join(OUT, f), os.path.join(stage, "vindr", f)
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
            n += 1
    for f in ("breast-level_annotations.csv", "finding_annotations.csv", "metadata.csv", "LICENSE.txt"):
        if os.path.exists(os.path.join(ROOT, f)):
            shutil.copy2(os.path.join(ROOT, f), stage)
    json.dump({"title": "vindr-mammo-png", "id": "tunaispir/vindr-mammo-png",
               "licenses": [{"name": "other"}]}, open(os.path.join(stage, "dataset-metadata.json"), "w"))
    # dataset (private) Claude tarafindan acildi -> once yeni surum dene; yoksa olustur (varsayilan PRIVATE)
    print(f"{n} PNG yukleniyor...", flush=True)
    r = subprocess.run(["kaggle", "datasets", "version", "-m", f"{n} PNG", "--dir-mode", "zip", "-p", stage])
    if r.returncode != 0:
        r = subprocess.run(["kaggle", "datasets", "create", "--dir-mode", "zip", "-p", stage])
    if r.returncode == 0:
        print("yuklendi:", n, "PNG -> https://www.kaggle.com/datasets/tunaispir/vindr-mammo-png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n1", type=int, default=N1, help="BI-RADS 1 meme sayisi (0: hic indirme; MSR'de 1 zaten bol)")
    ap.add_argument("--threads", type=int, default=THREADS, help="paralel indirme (internetin hizliysa 16-24)")
    ap.add_argument("--ters", action="store_true", help="listeyi sondan basa indir (ikinci pencere: ilkiyle ortada bulusur)")
    ap.add_argument("--parca", default="", help="i/n: listeyi n parcaya bol, yalniz i. parcayi indir (paralel pencereler)")
    ap.add_argument("--yukle", action="store_true", help="indirmeden, mevcut PNG'leri Kaggle'a yukle")
    a = ap.parse_args()
    N1, THREADS = a.n1, a.threads
    os.makedirs(OUT, exist_ok=True)
    if a.yukle:
        upload()
        sys.exit()
    TOOL = find_tool()
    if not TOOL:
        sys.exit("wget/curl bulunamadi (kurulum: dosyanin basindaki notlar)")
    print("indirme araci:", TOOL)
    pw = os.environ.get("PHYSIONET_PASS")
    if not pw:
        try:
            pw = getpass.getpass(f"PhysioNet parolasi ({USER}) [yazarken gorunmez, elle yaz + Enter]: ")
        except KeyboardInterrupt:  # Windows'ta yapistirma (Ctrl+V / sag tik) bazen Ctrl+C gibi algilaniyor
            print("\ngizli giris basarisiz; parola bu kez GORUNUR girilecek (ekrani kimse gormesin).")
            pw = input(f"PhysioNet parolasi ({USER}): ")
    pw = pw.strip()
    tmp = tempfile.mkdtemp(prefix="vindr_")
    for f in ("breast-level_annotations.csv", "finding_annotations.csv", "metadata.csv", "LICENSE.txt"):
        p = os.path.join(ROOT, f)
        if not os.path.exists(p):
            wget(f, p, pw)
    rows = select(pd.read_csv(os.path.join(ROOT, "breast-level_annotations.csv")))
    hazir = rows["image_id"].map(lambda i: os.path.exists(os.path.join(OUT, f"{i}.png")))
    todo = rows[~hazir]
    if a.parca:
        pi, pn = map(int, a.parca.split("/"))
        todo = todo.iloc[pi - 1::pn]
    if a.ters:
        todo = todo.iloc[::-1]
    print(f"toplam {len(rows)} goruntu | hazir {int(hazir.sum())} | indirilecek {len(todo)}", flush=True)
    st, t0 = {}, time.time()
    with ThreadPoolExecutor(THREADS) as ex:
        futs = {ex.submit(one, r, pw, tmp): r.image_id for r in todo.itertuples()}
        for n, fu in enumerate(as_completed(futs), 1):
            st[futs[fu]] = fu.result()
            el = time.time() - t0
            print(f"{n}/{len(todo)} {futs[fu]} {st[futs[fu]]} | {el / 60:.1f} dk, "
                  f"~{el / n * (len(todo) - n) / 60:.0f} dk kaldi", flush=True)
    rows["status"] = rows["image_id"].map(st).fillna("var")
    rows["path"] = "vindr/" + rows["image_id"] + ".png"
    rows.to_csv(os.path.join(ROOT, "meta_vindr.csv"), index=False)
    print("bitti:", rows["status"].str[:4].value_counts().to_dict())
    print("Kaggle'a yuklemek icin:  python vindr_yerel.py --yukle")
