"""Mamografi on isleme: egitim, Kaggle inference ve final gunu CPU inference ORTAK kodu.

Adimlar: 8/16-bit oku -> ters (beyaz arka plan) ise cevir -> yuzdelik germe ->
meme maskesi (Otsu + en buyuk bilesen; yazi etiketleri disarida kalir) -> bbox kirp ->
gogus duvari solda olacak sekilde yatay cevir -> (H, W) boyutuna getir. Cikti uint8.
"""
import cv2
import numpy as np


def read_gray(path):
    # cv2.imread Windows'ta ASCII disi yollari (ör. "İnbreast") acamiyor
    im = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(path)
    if im.ndim == 3:
        im = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    im = im.astype(np.float32)
    return im / (65535.0 if im.max() > 255 else 255.0)


def fix_inversion(img):
    # Kenar seridi arka plandir; arka plan parlaksa goruntu terstir (yarisma PNG'lerinin cogu)
    h, w = img.shape
    border = np.concatenate([img[:, : w // 20].ravel(), img[:, -w // 20:].ravel()])
    return 1.0 - img if np.median(border) > 0.5 else img


def breast_mask(img8):
    # Otsu yogun memelerde yagli dokuyu arka plan saniyor; arka plan ~0 oldugu icin sabit dusuk esik
    small = cv2.resize(img8, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    th = (cv2.GaussianBlur(small, (5, 5), 0) > 12).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(th, 8)
    if n <= 1:
        return np.ones_like(img8, dtype=bool)
    k = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    m = (lab == k).astype(np.uint8)
    # delikleri doldur: kenardan flood-fill edilemeyen arka plan = delik
    ff = np.pad(1 - m, 1, constant_values=1).astype(np.uint8)
    cv2.floodFill(ff, None, (0, 0), 0)
    m = m | ff[1:-1, 1:-1]
    m = cv2.resize(m.astype(np.float32), img8.shape[::-1], interpolation=cv2.INTER_LINEAR)
    return m > 0.5


def preprocess(path, size=(1024, 512)):
    img = fix_inversion(read_gray(path))
    lo, hi = np.percentile(img, (1, 99.5))
    img = np.clip((img - lo) / (hi - lo + 1e-6), 0, 1)
    img8 = (img * 255).astype(np.uint8)

    m = breast_mask(img8)
    img8 = np.where(m, img8, 0).astype(np.uint8)  # yazi/etiket ve artefakt disarida
    ys, xs = np.where(m)
    if len(ys) > 100:
        pad = 10
        img8 = img8[max(ys.min() - pad, 0): ys.max() + pad, max(xs.min() - pad, 0): xs.max() + pad]

    h, w = img8.shape
    if img8[:, w // 2:].mean() > img8[:, : w // 2].mean():  # gogus duvari sola
        img8 = img8[:, ::-1]

    H, W = size
    s = min(H / h, W / w)
    img8 = cv2.resize(np.ascontiguousarray(img8), (max(int(w * s), 1), max(int(h * s), 1)), interpolation=cv2.INTER_AREA)
    out = np.zeros((H, W), np.uint8)
    out[: img8.shape[0], : img8.shape[1]] = img8
    return out
# ---- egitim govdesi (src/preprocess.py bu dosyanin basina eklenerek train.py uretilir) ----
"""v6: v5 + Mammo-CLIP baslangic agirliklari (BIRADS_model_0684'teki fikir), Kaggle GPU.

v5'ten farklar:
- Kodlayici: timm tf_efficientnet_b2, agirliklar Mammo-CLIP B2 image_encoder'dan (UPMC mamografileriyle on egitimli;
  HF shawn24/Mammo-CLIP, CC BY-NC-SA 4.0). efficientnet_pytorch anahtarlari sirayla + sekil/ad kontroluyle timm'e
  eslenir (yerelde 260x260'ta referansla fark ~1e-5). 3 kanalli stem agirliklari toplanarak in_chans=1 yapilir.
- Normalizasyon Mammo-CLIP'inki: (x - 0.3089) / 0.2505 (config.json'a yazilir, infer.py okur).
- BN istatistikleri sabit (egitimde eval modunda); afin parametreler egitilir.
- Ogrenme orani: kodlayici 1e-4, bas 1e-3 (0684 tarifi).
- Holdout olgu kimliginin md5 hash'ine bagli: sizinti esigi/veri degisse de ayni olgular holdout'ta kalir.
Boyut 1024x512 ayni -> birads-cache-v5 onbellegi aynen kullanilir.

1) Kaynaklari bul (yarisma + msr-png-egitim1/2 cikti dosyalari).
2) Tum goruntuleri ortak on islemeden gecirip /kaggle/tmp'ye 1024x512 PNG olarak onbellekle.
3) Sizinti kontrolu: yarisma goruntuleriyle neredeyse ayni olan MSR olgularini egitimden cikar.
4) Olgu bazli %10 holdout ile egit, holdout'ta sinif carpani ara, yarisma testini tahmin et.
"""
import collections
import glob
import hashlib
import io
import json
import math
import os
import pickle
import random
import shutil
import time
import urllib.request
import zipfile
from multiprocessing.pool import ThreadPool  # cv2 GIL'i birakir; spawn'da betik yeniden calismaz

import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import cohen_kappa_score, f1_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

CFG = dict(backbone="tf_efficientnet_b2", init="mammoclip_b2", size=(1024, 512), epochs=12, bs=8,
           lr_enc=1e-4, lr_head=1e-3, wd=1e-2, freeze_bn=True, mean=0.3089279, std=0.25053555408335154,
           holdout=0.1, seed=42, train_seed=42, pl_oversample=3.0, use_inbreast=bool(os.environ.get("USE_INBREAST")), pool="gap+attnmil", mil2=True, use_vindr=True, use_tek=True, tek_val=0.2, leak_cos=0.97, workers=4,
           dp=False,  # v5 DataParallel ile 4. epoch'ta RAM'den oldu (Killed, ~100 dk); v4 tek GPU 16 epoch sorunsuz
           local_cache=False)  # True: hazir onbellek /kaggle/input'tan /kaggle/tmp'ye kopyalanip oradan okunur
CLASSES = [1, 2, 4, 5]
PSEUDO_CSV = open(os.environ["PSEUDO_FILE"]).read() if os.environ.get("PSEUDO_FILE") else None  # build_v11.py gomer
INPUT = os.environ.get("K_INPUT", "/kaggle/input")
CACHE = os.environ.get("K_CACHE", "/kaggle/tmp/cache")
OUT = os.environ.get("K_OUT", "/kaggle/working")
MCLIP_URL = "https://huggingface.co/shawn24/Mammo-CLIP/resolve/main/Pre-trained-checkpoints/b2-model-best-epoch-10.tar"
if os.environ.get("SMOKE"):  # yerel duman testi (MCLIP_CKPT: yerel Mammo-CLIP .tar yolu)
    CFG.update(size=(256, 128), epochs=1, bs=2, workers=0, local_cache=bool(os.environ.get("LOCAL_CACHE")))
os.makedirs(CACHE, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
# v21: v16 (olgu duzeyi MIL, 1024x512, seed 42) + VinDr-Mammo (meme duzeyinde guvenilir BI-RADS) -> v16 ile A/B
# v11: v10 + test pseudo-label (ayni tohum -> v10 ile temiz A/B). v10: v6 tarifi, farkli egitim tohumu (ensemble cesitliligi); holdout hash'i seed=42 ile ayni kalir
random.seed(CFG["train_seed"]); np.random.seed(CFG["train_seed"]); torch.manual_seed(CFG["train_seed"])
DEV = "cuda" if torch.cuda.is_available() else "cpu"
NGPU = torch.cuda.device_count()
# GPU'suz kernel (tunaispir/birads-cache-v5): yalniz on isleme onbellegini uretip cikti olarak kaydeder, egitim yok
CACHE_ONLY = DEV == "cpu" and not os.environ.get("SMOKE")
if CACHE_ONLY:
    CACHE = f"{OUT}/cache"
    os.makedirs(CACHE, exist_ok=True)
T0 = time.time()


def log(*a):
    print(f"[{(time.time() - T0) / 60:6.1f} dk]", *a, flush=True)


def ram():
    """Ana surec + DataLoader iscileri RSS ve sistemde bos bellek (GB): bellek buyumesini logdan gormek icin."""
    try:
        import psutil
        p = psutil.Process()
        rss = p.memory_info().rss + sum(c.memory_info().rss for c in p.children(recursive=True))
        return f"RAM rss {rss / 2**30:.1f} GB, bos {psutil.virtual_memory().available / 2**30:.1f} GB"
    except Exception as e:
        return f"RAM ? ({e!r})"


# ---------- Mammo-CLIP agirliklari (kod calistirmadan okunur) ----------
class _Stub:  # omegaconf nesneleri yerine: durum yalniz saklanir, hicbir metot cagrilmaz
    def __init__(self, *a, **k):
        pass

    def __setstate__(self, st):
        self.state = st


_DT = {"FloatStorage": torch.float32, "LongStorage": torch.int64, "HalfStorage": torch.float16}
_ALLOW = {("collections", "OrderedDict"): collections.OrderedDict,
          ("collections", "defaultdict"): collections.defaultdict,
          ("torch._utils", "_rebuild_tensor_v2"): torch._utils._rebuild_tensor_v2,
          ("__builtin__", "dict"): dict, ("__builtin__", "list"): list, ("__builtin__", "long"): int,
          ("builtins", "dict"): dict, ("builtins", "list"): list, ("builtins", "int"): int}


def mammoclip_image_encoder(path):
    """Checkpoint'teki image_encoder.* tensorlerini sirasiyla dondur.

    torch.load(weights_only=True) bu dosyada defaultdict yuzunden reddediyor; weights_only=False ise keyfi kod
    calistirabilir. Bu yuzden izin listeli kisitli unpickler: yalniz tensor/dict/list kurulur.
    """
    z = zipfile.ZipFile(path)
    pkl = [n for n in z.namelist() if n.endswith("/data.pkl")][0]
    root = pkl.rsplit("/", 1)[0]

    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if (mod, name) in _ALLOW:
                return _ALLOW[(mod, name)]
            if mod == "torch" and name in _DT:
                return name
            if mod.startswith("omegaconf") or (mod, name) == ("typing", "Any"):
                return type(name, (_Stub,), {})
            raise pickle.UnpicklingError(f"izin yok: {mod}.{name}")

        def persistent_load(self, pid):
            _, stype, key, _loc, _n = pid
            raw = z.read(f"{root}/data/{key}")
            t = torch.frombuffer(bytearray(raw), dtype=_DT[stype]) if raw else torch.empty(0, dtype=_DT[stype])
            return torch.storage.TypedStorage(wrap_storage=t.untyped_storage(), dtype=_DT[stype], _internal=True)

    sd = U(io.BytesIO(z.read(pkl))).load()["model"]
    return [(k[len("image_encoder."):], v.clone()) for k, v in sd.items() if k.startswith("image_encoder.")]


def load_mammoclip(enc):
    p = os.environ.get("MCLIP_CKPT") or f"{os.path.dirname(CACHE)}/mammoclip_b2.tar"
    if not os.path.exists(p):
        log("Mammo-CLIP indiriliyor:", MCLIP_URL)
        urllib.request.urlretrieve(MCLIP_URL, p + ".part")
        os.replace(p + ".part", p)
    src = mammoclip_image_encoder(p)
    dst = list(enc.state_dict().items())
    assert len(src) == len(dst), (len(src), len(dst))
    new = {}
    for (ks, vs), (kd, vd) in zip(src, dst):
        if kd == "conv_stem.weight" and vs.shape[1] == 3 and vd.shape[1] == 1:
            vs = vs.sum(1, keepdim=True)  # ayni gri goruntu 3 kanala -> agirliklar toplanir (birebir esdeger)
        assert vs.shape == vd.shape and ks.rsplit(".", 1)[-1] == kd.rsplit(".", 1)[-1], (ks, kd, vs.shape, vd.shape)
        new[kd] = vs.to(vd.dtype)
    enc.load_state_dict(new, strict=True)
    log("Mammo-CLIP agirliklari yuklendi:", len(new), "tensor")


def find(pattern):
    for depth in range(1, 6):
        hits = glob.glob(INPUT + "/" + "*/" * depth + pattern)
        if hits:
            return sorted(hits)
    return []


# ---------- 1) veri tablolari ----------
# v15: yarisma verisi eklenmemis hesapta (kurallari kabul etmemis) NO_COMP: sizinti listesi gomulu gelir, test tahmini yok
LEAK_CASES = None  # build_v15.py gomer (MSR/harici olgu kimlikleri; yarisma goruntusu icermez)
_sp = [p for p in find("sample_submission.csv") if "teknolig" not in p]
NO_COMP = not _sp
sub_path = _sp[0] if _sp else None
COMP = os.path.dirname(sub_path) if sub_path else None
log("yarisma:", COMP)
metas = find("meta_msr_*.csv")
log("msr meta:", metas)
img = pd.concat([pd.read_csv(m, dtype={"case": str}).assign(root=os.path.dirname(m)) for m in metas],
                ignore_index=True)
img["src_path"] = img["root"] + "/" + img["path"]
log("MSR goruntu:", len(img), "olgu:", img["case"].nunique())


def breast_rows(cases):
    """Olgu etiketi -> meme etiketi (kural: README / baslangic.md 6. bolum)."""
    rows = []
    for c in cases.itertuples():
        side = ("R" if isinstance(c.quad_R, str) else "") + ("L" if isinstance(c.quad_L, str) else "")
        if c.birads == 1:
            sel = {"L": 1.0, "R": 1.0}
        elif c.birads == 2:
            sel = {s: 1.0 for s in side} if side else {"L": 0.5, "R": 0.5}  # w=0.5 -> v16: olgu duzeyi MIL ciftti
        else:  # 4/5: yalniz bulgulu meme; karsi meme belirsiz -> alinmaz
            sel = {s: 1.0 for s in side}
        for s, w in sel.items():
            rows.append(dict(case=c.case, lat=s, birads=c.birads, w=w))
    return pd.DataFrame(rows)


cases = img.drop_duplicates("case")[["case", "birads", "quad_R", "quad_L"]]
br = breast_rows(cases)
have = set(img["case"] + "_" + img["view_code"])
br = br[br.apply(lambda r: f"{r.case}_{r.lat}CC" in have and f"{r.case}_{r.lat}MLO" in have, axis=1)]
br["cc"] = br["case"] + "_" + br["lat"] + "CC"
br["mlo"] = br["case"] + "_" + br["lat"] + "MLO"
br["src"] = "msr"
log("MSR meme sayisi:", len(br), br["birads"].value_counts().to_dict())

comp = pd.read_csv(sub_path) if sub_path else pd.DataFrame(dict(sample_id=pd.Series([], dtype=str)))
comp_imgs = {f"comp_{s}_{v}": f"{COMP}/test/{s}/{v}.png" for s in comp["sample_id"] for v in ("CC", "MLO")}
src = dict(zip(img["case"] + "_" + img["view_code"], img["src_path"]))
key2case = {k: k.split("_")[0] for k in src}


# ---- ek kaynaklar (yalniz egitimde; holdout MSR'den) ----
def norm_birads(v):
    s = str(v).strip().upper()
    return int(s[0]) if s[:1] in "1245" and s not in ("-",) else None


def add_lumina():
    xl = find("Benign_Cases.xlsx")
    if not xl:
        return []
    root, rows = os.path.dirname(xl[0]), []
    for kind in ("Benign", "Malign"):
        d = pd.read_excel(f"{root}/{kind}_Cases.xlsx")
        d["ID"] = d["ID"].ffill().astype(int)
        # BILATERAL (169 benign + 1 malign olgu): etiket iki meme icin gecerli -> L ve R satiri.
        # Eski kod ilk harfi ("B") alip {id}B_CC.png aradigi icin bu memeleri sessizce atliyordu.
        side = d["RIGHT_OR_LEFT"].astype(str).str.strip().str.upper()
        d["lat"] = side.map({"LEFT": ["L"], "RIGHT": ["R"], "BILATERAL": ["L", "R"]})
        d = d.dropna(subset=["lat"]).explode("lat")
        d["b"] = d["BIRADS"].map(norm_birads)
        for (i, lat), g in d.groupby(["ID", "lat"]):
            if g["b"].isna().any():  # 0/3/6/'-' iceren meme alinmaz
                continue
            cc, mlo = f"{root}/LUMINA_PNG/{kind}/{i}{lat}_CC.png", f"{root}/LUMINA_PNG/{kind}/{i}{lat}_MLO.png"
            if not (os.path.exists(cc) and os.path.exists(mlo)):
                continue
            case = f"lum{kind[0]}{i}"
            rows.append(dict(case=case, lat=lat, birads=int(g["b"].max()), w=1.0, cc=f"{case}_{lat}CC",
                             mlo=f"{case}_{lat}MLO", src="lumina", p_cc=cc, p_mlo=mlo))
    return rows


def add_mammomx():
    mm = find("meta_mammomx.csv")
    if not mm:
        return []
    root = os.path.dirname(mm[0])
    d = pd.read_csv(mm[0], dtype={"ImageID": str}).rename(columns={"Breast Density": "dens", "Patient Age": "age"})
    d["b"] = d["BIRADS"].str[1].astype(int)
    d = d[d["b"].isin([1, 2, 4, 5])].copy()
    d["num"] = d["ImageID"].str[:6].astype(int)
    d = d.sort_values("num")
    rows, used = [], set()
    # ayni hasta ardisik numarali: MLO icin +-3 icinde ayni taraf/BI-RADS/yogunluk/yas'li CC ara
    cc_pool = d[d["View"] == "CC"]
    for r in d[d["View"] == "MLO"].itertuples():
        cand = cc_pool[(abs(cc_pool["num"] - r.num) <= 3) & (cc_pool["Laterality"] == r.Laterality)
                       & (cc_pool["b"] == r.b) & (cc_pool["dens"] == r.dens)
                       & (cc_pool["age"] == r.age) & (~cc_pool["ImageID"].isin(used))]
        case = f"mmx{r.num}"
        if len(cand):
            c = cand.iloc[0]
            used.add(c["ImageID"])
            p_cc = f"{root}/{c['path']}"
        else:
            p_cc = f"{root}/{r.path}"  # tek gorunum: ayni goruntu iki kola
        used.add(r.ImageID)
        rows.append(dict(case=case, lat=r.Laterality, birads=r.b, w=1.0, cc=f"{case}_{r.Laterality}CC",
                         mlo=f"{case}_{r.Laterality}MLO", src="mammomx", p_cc=p_cc, p_mlo=f"{root}/{r.path}"))
    for r in d[(d["View"] == "CC") & (~d["ImageID"].isin(used))].itertuples():
        case = f"mmx{r.num}"
        rows.append(dict(case=case, lat=r.Laterality, birads=r.b, w=1.0, cc=f"{case}_{r.Laterality}CC",
                         mlo=f"{case}_{r.Laterality}MLO", src="mammomx", p_cc=f"{root}/{r.path}",
                         p_mlo=f"{root}/{r.path}"))
    return rows


def add_inbreast():
    # v13: Kaggle'daki INbreast kopyasi (orvile/...) resmi kaynak degil (kural 2) -> varsayilan KAPALI.
    rows = []
    if not CFG["use_inbreast"]:
        return rows
    for p in find("birads[1245]/*.png"):
        if "nbreast" not in p:
            continue
        b, stem = int(os.path.basename(os.path.dirname(p))[-1]), os.path.splitext(os.path.basename(p))[0]
        case = f"inb{stem}"
        rows.append(dict(case=case, lat="X", birads=b, w=1.0, cc=f"{case}_XCC", mlo=f"{case}_XMLO",
                         src="inbreast", p_cc=p, p_mlo=p))
    return rows


def add_vindr():
    """v21: VinDr-Mammo (PhysioNet, private dataset tunaispir/vindr-mammo-png). BI-RADS meme duzeyinde ve iki
    radyolog (+ hakem) okumasi -> tarafi kesin, guvenilir etiket (ozellikle BI-RADS 2). CC+MLO ikisi de inmis
    memeler alinir. DUA: veri paylasilmaz, dataset private kalir."""
    if not CFG["use_vindr"]:
        return []
    ann = find("breast-level_annotations.csv")
    pngs = {os.path.basename(p)[:-4]: p for p in find("vindr/*.png")}
    if not ann or not pngs:
        log("VinDr bulunamadi:", len(ann), "etiket dosyasi,", len(pngs), "PNG")
        return []
    d = pd.read_csv(ann[0])
    d["b"] = d["breast_birads"].astype(str).str.extract(r"(\d)")[0].astype(float)
    d = d[d["view_position"].isin(["CC", "MLO"]) & d["image_id"].isin(pngs)]
    rows = []
    for (st, lat), g in d.groupby(["study_id", "laterality"]):
        if g["b"].nunique() != 1 or not {"CC", "MLO"} <= set(g["view_position"]):
            continue
        b = int(g["b"].iloc[0])
        if b not in (1, 2, 4, 5):
            continue
        cc = g[g["view_position"] == "CC"]["image_id"].iloc[0]
        mlo = g[g["view_position"] == "MLO"]["image_id"].iloc[0]
        case = f"vd{st}"
        rows.append(dict(case=case, lat=lat, birads=b, w=1.0, cc=f"{case}_{lat}CC", mlo=f"{case}_{lat}MLO",
                         src="vindr", p_cc=pngs[cc], p_mlo=pngs[mlo]))
    log("VinDr meme:", len(rows), pd.Series([r["birads"] for r in rows]).value_counts().sort_index().to_dict())
    return rows


extra = pd.DataFrame(add_lumina() + add_mammomx() + add_inbreast() + add_vindr())
if len(extra):
    log("ek kaynaklar:", extra.groupby(["src", "birads"]).size().unstack(fill_value=0).to_dict("index"))
    for r in extra.itertuples():
        src[r.cc], src[r.mlo] = r.p_cc, r.p_mlo
        key2case[r.cc] = key2case[r.mlo] = r.case
    br = pd.concat([br, extra.drop(columns=["p_cc", "p_mlo"])], ignore_index=True)
src.update(comp_imgs)

# ---- v23: alphanzcan/teknolig-birads (1300 meme, etiketli, 325'er). md5 ile %20 tek-val (yalniz olcum) ----
_tp = sorted(p for p in glob.glob(INPUT + "/**/sample_submission.csv", recursive=True) if "teknolig" in p) if CFG["use_tek"] else []
assert _tp or not CFG["use_tek"], "teknolig sample_submission.csv bulunamadi"
tek = pd.read_csv(_tp[0], dtype={"sample_id": str}) if _tp else pd.DataFrame(columns=["sample_id", "birads"])
TEKD = os.path.dirname(_tp[0]) + "/test" if _tp else None
_hv = lambda c: int(hashlib.md5(f"tek42_{c}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
tek["val"] = [_hv(c) < CFG["tek_val"] for c in tek["sample_id"]]
tek_imgs = {f"tek_{s}_{v}": f"{TEKD}/{s}/{v}.png" for s in tek["sample_id"] for v in ("CC", "MLO")}
tek_imgs = {k: v for k, v in tek_imgs.items() if os.path.exists(v)}
src.update(tek_imgs)
for k in tek_imgs:
    key2case[k] = "tk" + k[4:k.rfind("_")]
TEKVAL_KEYS = {f"tek_{s}_{v}" for s in tek.loc[tek["val"], "sample_id"] for v in ("CC", "MLO")}
log("teknolig:", len(tek), "| val:", int(tek["val"].sum()), "| goruntu:", len(tek_imgs))


# ---------- 2) on isleme onbellegi ----------
# Hazir onbellek: birads-cache-v5 kernel ciktisi (ayni preprocess + ayni boyut). Yoksa/eksikse burada uretilir.
CACHE_IN = None
if not CACHE_ONLY:
    for m in find("onbellek.json"):
        if tuple(json.load(open(m))["size"]) == tuple(CFG["size"]):
            CACHE_IN = os.path.dirname(m) + "/cache"
    log("hazir onbellek:", CACHE_IN)
PNG_OPT = [cv2.IMWRITE_PNG_COMPRESSION, 6] if CACHE_ONLY else []  # kayipsiz; yalniz cikti boyutunu kucultur


def cache_one(kv):
    key, path = kv
    dst = f"{CACHE}/{key}.png"
    if CACHE_IN and os.path.exists(f"{CACHE_IN}/{key}.png"):
        dst = f"{CACHE_IN}/{key}.png"
        if CFG["local_cache"]:  # egitimde /kaggle/input yerine yerel diskten oku (v5 RAM suphesi #2)
            loc = f"{CACHE}/{key}.png"
            if not os.path.exists(loc):
                shutil.copyfile(dst, loc)
            dst = loc
    try:
        if not os.path.exists(dst):
            cv2.imwrite(dst, preprocess(path, CFG["size"]), PNG_OPT)
        t = cv2.resize(cv2.imread(dst, 0), (32, 64), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
        t -= t.mean()
        return key, (t / (np.linalg.norm(t) + 1e-6), dst)
    except Exception as e:
        print("HATA", key, path, repr(e), flush=True)
        return key, None


with ThreadPool(os.cpu_count()) as pool:
    res = dict(pool.imap_unordered(cache_one, src.items(), chunksize=64))
thumbs = {k: (v[0] if v is not None else None) for k, v in res.items()}
PATH = {k: v[1] for k, v in res.items() if v is not None}
bad = [k for k, v in thumbs.items() if v is None]
log("onbellek tamam:", len(thumbs), "hatali:", len(bad), "| hazirdan:",
    sum(CACHE_IN is not None and p.startswith(CACHE_IN) for p in PATH.values()), "| yerel kopya:", CFG["local_cache"])
if CACHE_ONLY:
    json.dump(dict(size=list(CFG["size"]), n=len(PATH), bad=bad), open(f"{OUT}/onbellek.json", "w"))
    log("yalniz onbellek modu (GPU yok): egitim yapilmadi, bitti")

if not CACHE_ONLY:  # ---- bundan sonrasi egitim (GPU) ----
    # ---------- 3) sizinti kontrolu ----------
    ck = [k for k in comp_imgs if thumbs.get(k) is not None]
    ek = [k for k in thumbs if not k.startswith("comp_") and k not in TEKVAL_KEYS and thumbs[k] is not None]
    if NO_COMP:
        assert LEAK_CASES, "yarisma verisi yok ve gomulu sizinti listesi yok"
        ck = ek[:1]  # sahte hedef: asagidaki hesap yalniz bicim icin; olgular gomulu listeden alinir
    C = torch.tensor(np.stack([thumbs[k] for k in ck]), device=DEV)
    E = torch.tensor(np.stack([thumbs[k] for k in ek]), device=DEV)
    best_s, best_j = [], []
    for i in range(0, len(E), 8192):
        s = E[i:i + 8192] @ C.T
        v, j = s.max(1)
        best_s.append(v.cpu()); best_j.append(j.cpu())
    best_s = torch.cat(best_s).numpy(); best_j = torch.cat(best_j).numpy()
    leak = pd.DataFrame(dict(ext=ek, comp=[ck[j] for j in best_j], cos=best_s)).sort_values("cos", ascending=False)
    leak.to_csv(f"{OUT}/leak_report.csv", index=False)
    leak_cases = set(leak.loc[leak["cos"] >= CFG["leak_cos"], "ext"].map(key2case))
    if NO_COMP:
        leak_cases = set(LEAK_CASES)
        log("NO_COMP: sizinti listesi gomulu:", len(leak_cases), "olgu")
    leak["case"] = leak["ext"].map(key2case)
    log("sizinti kaynak bazinda:", br[br["case"].isin(leak_cases)].groupby("src").size().to_dict())
    log("sizinti: cos>=%.2f olan harici goruntu:" % CFG["leak_cos"], int((leak["cos"] >= CFG["leak_cos"]).sum()),
        "olgu:", len(leak_cases), "| cos dagilimi p50/p99/max:",
        np.percentile(best_s, [50, 99]).round(3), best_s.max().round(3))
    for t in (0.90, 0.95, 0.97, 0.99, 0.995):
        log(f"  cos>={t}: {(best_s >= t).sum()} goruntu")
    br = br[~br["case"].isin(leak_cases)]
    # v23: (a) tek-val ile ortusen egitim olgulari egitimden cikar (tek-val durust olsun)
    #      (b) MSR holdout ile ortusen teknolig egitim ornekleri cikar (MSR holdout durust olsun)
    def maxcos(keys, targets):
        keys = [k for k in keys if thumbs.get(k) is not None]; targets = [k for k in targets if thumbs.get(k) is not None]
        if not keys or not targets:
            return pd.Series(dtype=float)
        T = torch.tensor(np.stack([thumbs[k] for k in targets]), device=DEV); out = []
        for i in range(0, len(keys), 8192):
            out.append((torch.tensor(np.stack([thumbs[k] for k in keys[i:i + 8192]]), device=DEV) @ T.T).max(1)[0].cpu())
        return pd.Series(torch.cat(out).numpy(), index=keys)
    _h01 = lambda c: int(hashlib.md5(f"ho{CFG['seed']}_{c}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    _msr = set(br.loc[br["src"] == "msr", "case"])
    ho_keys = [k for k in src if k in thumbs and not k.startswith(("comp_", "tek_")) and key2case.get(k) in _msr
               and _h01(key2case[k]) < CFG["holdout"]]
    mc_a = maxcos([k for k in ek if not k.startswith("tek_")], TEKVAL_KEYS)
    TEKVAL_LEAK = {key2case[k] for k in mc_a.index[mc_a >= CFG["leak_cos"]]}
    mc_b = maxcos([k for k in tek_imgs if k not in TEKVAL_KEYS], ho_keys)
    TEK_HO_LEAK = {key2case[k] for k in mc_b.index[mc_b >= CFG["leak_cos"]]}
    log("v23 sizinti: tek-val ile ortusen egitim olgusu", len(TEKVAL_LEAK), "| MSR holdout ile ortusen teknolig", len(TEK_HO_LEAK),
        "| teknolig-yarisma800 ortusen", sum(c.startswith("tk") for c in leak_cases))
    br = br[~br["cc"].isin(bad) & ~br["mlo"].isin(bad)]
    log("sizinti sonrasi meme:", len(br), br["birads"].value_counts().to_dict())
    del res, C, E, best_s, best_j, leak  # kucuk resimler (~350 MB) egitimde gerekmiyor; iscilere kopyalanmasin
    thumbs = None
    import gc; gc.collect(); torch.cuda.empty_cache()
    log(ram())

    # ---------- 4) holdout (olgu bazli) ----------
    ucases = sorted(br.loc[br["src"] == "msr", "case"].unique())  # holdout yalniz MSR (yarismaya en yakin)
    # hash'e bagli: v5'te sinirdaki tek bir sizinti eslesmesi rng.choice'u kaydirip bambaska holdout seciyordu
    h01 = lambda c: int(hashlib.md5(f"ho{CFG['seed']}_{c}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    ho = {c for c in ucases if h01(c) < CFG["holdout"]}
    tr, va = br[~br["case"].isin(ho)].reset_index(drop=True), br[br["case"].isin(ho)].reset_index(drop=True)
    log("train:", len(tr), "holdout:", len(va), "olgu:", len(ho), va["birads"].value_counts().to_dict())
    # v11: pseudo-label. Etiket goruntu disindan degil, v6+v7+v8(+v9) ensemble'inin kendi Sinkhorn tahmini;
    # sinif basina en guvenilir 150 test ornegi (src/make_pseudo.py). Holdout MSR'de, etkilenmez.
    import io
    if PSEUDO_CSV is None:
        pl = pd.DataFrame(columns=["sample_id", "birads"])
    else:
        pl = pd.read_csv(io.StringIO(PSEUDO_CSV), dtype={"sample_id": str})
    pl = pl[pl["sample_id"].isin(set(comp["sample_id"].astype(str)))]
    pl = pd.DataFrame(dict(case="pl_" + pl["sample_id"], lat="X", birads=pl["birads"].astype(int), w=1.0,
                           cc="comp_" + pl["sample_id"] + "_CC", mlo="comp_" + pl["sample_id"] + "_MLO", src="pseudo"))
    pl = pl[pl["cc"].isin(PATH) & pl["mlo"].isin(PATH)]
    tr["sw"] = 1.0
    pl["sw"] = CFG["pl_oversample"]
    tr = pd.concat([tr, pl], ignore_index=True)
    log("pseudo-label:", len(pl), pl["birads"].value_counts().sort_index().to_dict(), "| train:", len(tr))
    tr = tr[~tr["case"].isin(TEKVAL_LEAK)].reset_index(drop=True)
    def tek_rows(d):
        return pd.DataFrame(dict(case="tk" + d["sample_id"], lat="X", birads=d["birads"].astype(int).values, w=1.0,
                                 cc="tek_" + d["sample_id"] + "_CC", mlo="tek_" + d["sample_id"] + "_MLO", src="tek"))
    tt = tek_rows(tek[~tek["val"]]); tt = tt[~tt["case"].isin(leak_cases | TEK_HO_LEAK) & tt["cc"].isin(PATH) & tt["mlo"].isin(PATH)]
    tt["sw"] = 1.0
    tv = tek_rows(tek[tek["val"]]); tv = tv[tv["cc"].isin(PATH) & tv["mlo"].isin(PATH)].reset_index(drop=True)
    tr = pd.concat([tr, tt], ignore_index=True)
    log("teknolig egitim:", len(tt), tt["birads"].value_counts().sort_index().to_dict(), "| tek-val:", len(tv),
        "| train:", len(tr))


    class TwoView(Dataset):
        def __init__(self, df, train):
            self.df, self.train = df, train

        def __len__(self):
            return len(self.df)

        def load(self, key):
            im = cv2.imread(PATH[key], 0).astype(np.float32) / 255
            if self.train:
                H, W = im.shape
                a, s = np.random.uniform(-10, 10), np.random.uniform(0.9, 1.1)
                M = cv2.getRotationMatrix2D((0, H / 2), a, s)
                M[:, 2] += [np.random.uniform(-0.03, 0.03) * W, np.random.uniform(-0.05, 0.05) * H]
                im = cv2.warpAffine(im, M, (W, H), borderValue=0)
                if np.random.rand() < 0.5:
                    im = np.clip(im, 0, 1) ** np.random.uniform(0.7, 1.4)
                im = im * np.random.uniform(0.85, 1.15) + np.random.uniform(-0.08, 0.08)
                if np.random.rand() < 0.5:  # ust-alt cevirme (gogus duvari solda kalir)
                    im = im[::-1]
            return torch.from_numpy(np.ascontiguousarray((np.clip(im, 0, 1) - CFG["mean"]) / CFG["std"]))[None]

        def __getitem__(self, i):
            r = self.df.iloc[i]
            y = CLASSES.index(r["birads"]) if "birads" in r and not pd.isna(r["birads"]) else -1
            return self.load(r["cc"]), self.load(r["mlo"]), y, float(r.get("w", 1.0)), int(r.get("amb", 0))


    class Net(nn.Module):
        def __init__(self, name, init=None):
            super().__init__()
            # v15: global_pool='' -> 4. asama haritasi; GAP + iki gorunumun ortak kapili dikkat-MIL havuzu (GMIC/MIL-PF)
            self.enc = timm.create_model(name, pretrained=init is None, in_chans=1, num_classes=0, global_pool="")
            if init == "mammoclip_b2":
                load_mammoclip(self.enc)
            d = self.enc.num_features
            self.attn = nn.ModuleDict(dict(V=nn.Linear(d, 256), U=nn.Linear(d, 256), w=nn.Linear(256, 1)))
            self.head = nn.Sequential(nn.Linear(3 * d, 512), nn.GELU(), nn.Dropout(0.3), nn.Linear(512, 4))

        def forward(self, cc, mlo):
            b = cc.shape[0]
            # autocast burada da: DataParallel replikalari ayri is parcaciklarinda kosar
            with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
                fm = self.enc(torch.cat([cc, mlo]))  # (2b, C, h, w)
                g = fm.mean((2, 3))
                t = fm.flatten(2).transpose(1, 2)  # (2b, hw, C)
                t = torch.cat([t[:b], t[b:]], 1)  # (b, 2hw, C): CC + MLO jetonlari tek torba
                a = self.attn["w"](torch.tanh(self.attn["V"](t)) * torch.sigmoid(self.attn["U"](t)))  # (b, 2hw, 1)
                m = (a.float().softmax(1).to(t.dtype) * t).sum(1)
                return self.head(torch.cat([g[:b], g[b:], m], 1))


    def predict(model, df, tta=True):
        dl = DataLoader(TwoView(df, False), batch_size=CFG["bs"] * 2, num_workers=CFG["workers"])
        model.eval(); out = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
            for cc, mlo, *_ in dl:
                cc, mlo = cc.to(DEV), mlo.to(DEV)
                p = model(cc, mlo).float().softmax(1)
                if tta:
                    p = (p + model(cc.flip(2), mlo.flip(2)).float().softmax(1)) / 2
                out.append(p.cpu())
        return torch.cat(out).numpy()


    def macro_f1(y, p, mult=None):
        pred = (p * (mult if mult is not None else 1)).argmax(1)
        return f1_score(y, pred, labels=range(4), average="macro", zero_division=0)


    # v16: tarafi bilinmeyen BI-RADS 2 olgusu (MSR, iki meme w=0.5) tek birim: iki memesi ayni batch'te ardisik,
    # kayip -log P(olgu=2) = -log[(p1L+p2L)(p1R+p2R) - p1L p1R] (hicbir meme 4/5 degil ve en az biri 2).
    # Diger memeler tek birim (CE). Ornekleme birim duzeyinde sinif dengeli (v15'te sinif 2 kutlesi w=0.5 yuzunden ~yari).
    tr = tr.reset_index(drop=True)
    tr["amb"] = 0
    if CFG["mil2"]:
        m2 = (tr["birads"] == 2) & (tr["w"] == 0.5) & (tr["src"] == "msr")
        both = tr[m2].groupby("case").size()
        tr.loc[m2 & tr["case"].isin(both[both == 2].index), "amb"] = 1
    units = [list(g.index) for _, g in tr[tr["amb"] == 1].groupby("case")] + [[i] for i in tr.index[tr["amb"] == 0]]
    u_cls = np.array([tr.at[u[0], "birads"] for u in units])
    u_sw = np.array([tr.at[u[0], "sw"] * (1.0 if len(u) == 2 else tr.at[u[0], "w"]) for u in units])
    u_n = pd.Series(u_cls).map(pd.Series(u_cls).value_counts()).values
    u_wt = torch.tensor(u_sw / u_n, dtype=torch.double)
    log("v16 birimler:", len(units), "| MIL ciftleri:", int((tr["amb"] == 1).sum() // 2), "| sinif:",
        pd.Series(u_cls).value_counts().sort_index().to_dict())

    class UnitBatches(torch.utils.data.Sampler):
        """Her batch en fazla bs meme; cift asla bolunmez. Epoch basina len(tr)//bs batch."""
        def __init__(self):
            self.nb = len(tr) // CFG["bs"]

        def __len__(self):
            return self.nb

        def __iter__(self):
            for _ in range(self.nb):
                b = []
                while True:
                    u = units[int(torch.multinomial(u_wt, 1))]
                    if len(b) + len(u) > CFG["bs"]:
                        break
                    b += u
                    if len(b) == CFG["bs"]:
                        break
                yield b

    dl = DataLoader(TwoView(tr, True), batch_sampler=UnitBatches(), num_workers=CFG["workers"],
                    pin_memory=True, persistent_workers=CFG["workers"] > 0)


    def unit_loss(logits, y, w, amb):
        """Tekil memeler CE*w (w=1), MIL ciftleri -log P(olgu=2); birim basina ortalama."""
        lf = logits.float()
        ce = F.cross_entropy(lf, y, reduction="none", label_smoothing=0.05) * w
        single = amb == 0
        tot, nu = ce[single].sum(), single.sum()
        idx = torch.nonzero(amb == 1).flatten()
        if len(idx):
            p = lf[idx].softmax(1).view(-1, 2, 4)  # ardisik ciftler
            a = p[:, :, 0] + p[:, :, 1]
            pc = a[:, 0] * a[:, 1] - p[:, 0, 0] * p[:, 1, 0]
            tot = tot - torch.log(pc.clamp_min(1e-6)).sum()
            nu = nu + len(idx) // 2
        return tot / nu.clamp_min(1)
    model = Net(CFG["backbone"], CFG["init"]).to(DEV).to(memory_format=torch.channels_last)
    use_dp = NGPU > 1 and CFG["dp"]
    net = nn.DataParallel(model) if use_dp else model
    log("GPU:", NGPU, [torch.cuda.get_device_name(i) for i in range(NGPU)], "| DataParallel:", use_dp, "|", ram())


    def set_train(m):
        m.train()
        if CFG["freeze_bn"]:  # on egitimli (mamografi) BN istatistikleri korunur; kucuk batch'te gurultulu olmaz
            for mod in m.enc.modules():
                if isinstance(mod, nn.modules.batchnorm._BatchNorm):
                    mod.eval()


    groups = [dict(params=model.enc.parameters(), lr=CFG["lr_enc"]),
              dict(params=list(model.head.parameters()) + list(model.attn.parameters()), lr=CFG["lr_head"])]
    opt = torch.optim.AdamW(groups, weight_decay=CFG["wd"])
    steps = CFG["epochs"] * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[CFG["lr_enc"], CFG["lr_head"]], total_steps=steps,
                                                pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=DEV == "cuda")
    yv = va["birads"].map(CLASSES.index).values
    best, hist = -1, []
    for ep in range(CFG["epochs"]):
        set_train(model); tl, n = 0, 0
        for cc, mlo, y, w, amb in dl:
            cc, mlo, y, w, amb = cc.to(DEV), mlo.to(DEV), y.to(DEV), w.to(DEV).float(), amb.to(DEV)
            with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
                logits = net(cc, mlo)
            loss = unit_loss(logits, y, w, amb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item() * len(y); n += len(y)
        pv = predict(net, va, tta=False)
        f1 = macro_f1(yv, pv)
        per = f1_score(yv, pv.argmax(1), labels=range(4), average=None, zero_division=0).round(3).tolist()
        hist.append(dict(ep=ep, loss=tl / n, f1=f1, per=per))
        if len(tv):
            ptv = predict(net, tv, tta=False); ytv = tv["birads"].map(CLASSES.index).values
            hist[-1]["tek_f1"] = macro_f1(ytv, ptv)
            log(f"   tek-val macroF1 {hist[-1]['tek_f1']:.4f} sinif {f1_score(ytv, ptv.argmax(1), labels=range(4), average=None, zero_division=0).round(3).tolist()}")
        log(f"ep {ep} loss {tl / n:.4f} holdout macroF1 {f1:.4f} sinif {per} | {ram()}")
        if f1 > best:
            best = f1
            torch.save(model.state_dict(), f"{OUT}/model.pt")

    # ---------- 5) carpan aramasi + yarisma tahmini ----------
    model.load_state_dict(torch.load(f"{OUT}/model.pt", map_location=DEV, weights_only=True))
    pv = predict(net, va)
    # holdout'u test gibi dengeli tart: her sinif esit agirlikli macro F1 zaten dengeli; carpan koordinat aramasi
    mult = np.ones(4)
    for _ in range(3):
        for k in range(4):
            cand = [(macro_f1(yv, pv, np.r_[mult[:k], m, mult[k + 1:]]), m) for m in np.exp(np.linspace(-1.5, 1.5, 31))]
            mult[k] = max(cand)[1]
    f_raw, f_mult = macro_f1(yv, pv), macro_f1(yv, pv, mult)
    qwk = cohen_kappa_score(yv, (pv * mult).argmax(1), weights="quadratic")
    log(f"holdout TTA macroF1 {f_raw:.4f} | carpanli {f_mult:.4f} | QWK {qwk:.4f} | carpan {mult.round(2)}")

    te = pd.DataFrame(dict(sample_id=comp["sample_id"]))
    te["cc"] = "comp_" + te["sample_id"] + "_CC"
    te["mlo"] = "comp_" + te["sample_id"] + "_MLO"
    pt = predict(net, te) if len(te) else np.zeros((0, 4), np.float32)  # NO_COMP: test tahmini model.pt ile ayrica
    if len(te):
        np.save(f"{OUT}/test_probs.npy", pt)
    np.save(f"{OUT}/holdout_probs.npy", pv)
    if len(tv):
        ptv = predict(net, tv); ytv = tv["birads"].map(CLASSES.index).values
        tv.assign(**{f"p{c}": ptv[:, i] for i, c in enumerate(CLASSES)}).to_csv(f"{OUT}/tekval_probs.csv", index=False)
        log(f"tek-val (TTA) macroF1 {macro_f1(ytv, ptv):.4f} acc {(ptv.argmax(1) == ytv).mean():.4f}")
    # ensemble icin: holdout satirlari olgu/meme anahtariyla (hash holdout'u surumler arasi sabit)
    va[["case", "lat", "birads", "src"]].assign(**{f"p{c}": pv[:, i] for i, c in enumerate(CLASSES)}).to_csv(
        f"{OUT}/holdout_probs.csv", index=False)
    use = mult if f_mult > f_raw + 0.005 else np.ones(4)
    # infer.py / export_onnx.py icin
    json.dump(dict(backbone=CFG["backbone"], size=list(CFG["size"]), mean=CFG["mean"], std=CFG["std"], pool=CFG["pool"],
                   mult=use.tolist()), open(f"{OUT}/config.json", "w"), indent=1)
    te["birads"] = [CLASSES[i] for i in (pt * use).argmax(1)]
    te[["sample_id", "birads"]].to_csv(f"{OUT}/submission.csv", index=False)
    log("test tahmin dagilimi:", te["birads"].value_counts().to_dict())
    json.dump(dict(cfg=CFG, hist=hist, holdout_f1=f_raw, holdout_f1_mult=f_mult, qwk=qwk, mult=mult.tolist(),
                   used_mult=use.tolist(), leak_cases=len(leak_cases), n_train=len(tr), n_val=len(va)),
              open(f"{OUT}/result.json", "w"), indent=1)
    log("bitti")

