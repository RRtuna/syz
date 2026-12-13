"""Dogrusal yoklama (linear probe): hangi on egitimli kodlayici BI-RADS icin daha iyi baslangic?

Uzun bir B5 egitimine (~10 GPU saati) girmeden once, kodlayicilar DONUK kullanilir: her meme icin CC ve MLO
goruntusunden havuzlanmis ozellik cikarilir, [cc, mlo] birlestirilir ve lojistik regresyon egitilir.
Skor: v6/v7 ile AYNI holdout (birads-train-v7 ciktisindaki holdout_probs_tta.csv, 1107 meme) uzerinde Macro F1,
ayrica test gibi dengeli alt orneklerde argmax / Sinkhorn.

Adaylar (CFG["models"]):
  imagenet_b2   : timm tf_efficientnet_b2 ImageNet (referans: alana ozgu on egitim ne kadar kazandiriyor?)
  mammoclip_b2  : Mammo-CLIP B2 (v6/v7 baslangici)
  mammoclip_b5  : Mammo-CLIP B5 (b5-model-best-epoch-7.tar; timm tf_efficientnet_b5 eslemesi yerelde dogrulandi,
                  456x456'da fark ~1e-6)
  mammofm_b5    : Mammo-FM (batmanLab/Mammo-FM) -- LISANS TEYIDI BEKLIYOR, varsayilan KAPALI.
                  Ozel akademik lisans: yalniz akademik kurum / kar amaci gutmeyen arastirma; agirliklar
                  yeniden dagitilamaz. USE_MAMMOFM=1 ortam degiskeni ya da CFG ile acilir.

Girdi: birads-cache-v5 (1024x512 on islenmis PNG; egitimle ayni preprocess), msr-png-egitim1/2 (meta),
birads-train-v7 (holdout listesi + leak_report.csv). Yalniz MSR memeleri; sizinti olgulari (cos>=0.97) egitimden
cikar (yoklama yalniz secim icin olsa da egitim kosullari ayni kalsin).
Maliyet tahmini: ~6000 egitim + 1107 holdout meme = ~14k goruntu; T4'te ~30-45 dk.
"""
import collections
import glob
import hashlib
import io
import json
import os
import pickle
import time
import urllib.request
import zipfile

import cv2
import numpy as np
import pandas as pd
import timm
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

HF = "https://huggingface.co"
MODELS = {
    "imagenet_b2": dict(timm="tf_efficientnet_b2", url=None, mean=0.449, std=0.226),
    "mammoclip_b2": dict(timm="tf_efficientnet_b2", mean=0.3089279, std=0.25053555408335154,
                         url=f"{HF}/shawn24/Mammo-CLIP/resolve/main/Pre-trained-checkpoints/b2-model-best-epoch-10.tar"),
    "mammoclip_b5": dict(timm="tf_efficientnet_b5", mean=0.3089279, std=0.25053555408335154,
                         url=f"{HF}/shawn24/Mammo-CLIP/resolve/main/Pre-trained-checkpoints/b5-model-best-epoch-7.tar"),
    # normalizasyon Mammo-CLIP ile ayni kod tabanindan varsayildi (dogrulanmadi)
    "mammofm_b5": dict(timm="tf_efficientnet_b5", mean=0.3089279, std=0.25053555408335154,
                       url=f"{HF}/batmanLab/Mammo-FM/resolve/main/Mammo-FM_BatmanlabTrained_CLIP.tar"),
}
CFG = dict(models=["imagenet_b2", "mammoclip_b2", "mammoclip_b5"], n_per_class=1500, bs=16, workers=4, seed=0,
           Cs=[0.0003, 0.001, 0.003, 0.01, 0.03, 0.1], reps=200)
if os.environ.get("USE_MAMMOFM") == "1":
    CFG["models"].append("mammofm_b5")
CLASSES = [1, 2, 4, 5]
INPUT = os.environ.get("K_INPUT", "/kaggle/input")
OUT = os.environ.get("K_OUT", "/kaggle/working")
TMP = os.environ.get("K_TMP", "/kaggle/tmp")
SMOKE = bool(os.environ.get("SMOKE"))
if SMOKE:
    CFG.update(n_per_class=20, bs=2, workers=0, reps=5)
os.makedirs(TMP, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
T0 = time.time()


def log(*a):
    print(f"[{(time.time() - T0) / 60:6.1f} dk]", *a, flush=True)


def find(pattern):
    for depth in range(1, 6):
        hits = glob.glob(INPUT + "/" + "*/" * depth + pattern)
        if hits:
            return sorted(hits)
    return []


# ---------- agirliklar: kod calistirmadan okunur (train_v7 ile ayni kisitli unpickler) ----------
class _Stub:
    def __init__(self, *a, **k):
        pass

    def __setstate__(self, st):
        self.state = st


_DT = {"FloatStorage": torch.float32, "LongStorage": torch.int64, "HalfStorage": torch.float16,
       "BFloat16Storage": torch.bfloat16}
_ALLOW = {("collections", "OrderedDict"): collections.OrderedDict,
          ("collections", "defaultdict"): collections.defaultdict,
          ("torch._utils", "_rebuild_tensor_v2"): torch._utils._rebuild_tensor_v2,
          ("__builtin__", "dict"): dict, ("__builtin__", "list"): list, ("__builtin__", "long"): int,
          ("builtins", "dict"): dict, ("builtins", "list"): list, ("builtins", "int"): int}


def image_encoder_tensors(path):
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

    obj = U(io.BytesIO(z.read(pkl))).load()
    sd = obj.get("model", obj) if isinstance(obj, dict) else obj
    pre = "image_encoder."
    out = [(k[len(pre):], v.clone()) for k, v in sd.items() if k.startswith(pre)]
    if not out:
        raise RuntimeError(f"image_encoder.* yok; ust anahtarlar: {list(obj)[:10]} | ilk: {list(sd)[:10]}")
    return out


def build(name):
    m = MODELS[name]
    if m["url"] is None:
        enc = timm.create_model(m["timm"], pretrained=True, in_chans=1, num_classes=0)
    else:
        p = f"{TMP}/{name}.tar"
        if not os.path.exists(p):
            log(name, "indiriliyor:", m["url"])
            urllib.request.urlretrieve(m["url"], p + ".part")
            os.replace(p + ".part", p)
        src = image_encoder_tensors(p)
        enc = timm.create_model(m["timm"], pretrained=False, in_chans=1, num_classes=0)
        dst = list(enc.state_dict().items())
        assert len(src) == len(dst), (name, len(src), len(dst))
        new = {}
        for (ks, vs), (kd, vd) in zip(src, dst):
            if kd == "conv_stem.weight" and vs.shape[1] == 3:
                vs = vs.sum(1, keepdim=True)
            assert vs.shape == vd.shape and ks.rsplit(".", 1)[-1] == kd.rsplit(".", 1)[-1], (ks, kd)
            new[kd] = vs.to(vd.dtype)
        enc.load_state_dict(new, strict=True)
        os.remove(p)  # disk: B5 tar ~1.6-2.1 GB
    return enc.eval().to(DEV)


# ---------- veri ----------
metas = find("meta_msr_*.csv")
img = pd.concat([pd.read_csv(m, dtype={"case": str}) for m in metas], ignore_index=True)
cases = img.drop_duplicates("case")[["case", "birads", "quad_R", "quad_L"]]
rows = []
for c in cases.itertuples():  # train_v7 breast_rows ile ayni kural
    side = ("R" if isinstance(c.quad_R, str) else "") + ("L" if isinstance(c.quad_L, str) else "")
    sel = ({"L": 1.0, "R": 1.0} if c.birads == 1 else
           ({s: 1.0 for s in side} if side else {"L": 0.5, "R": 0.5}) if c.birads == 2 else {s: 1.0 for s in side})
    rows += [dict(case=c.case, lat=s, birads=c.birads, w=w) for s, w in sel.items()]
br = pd.DataFrame(rows)

cache_json = [m for m in find("onbellek.json") if tuple(json.load(open(m))["size"]) == (1024, 512)]
CACHE = os.path.dirname(cache_json[0]) + "/cache"
log("onbellek:", CACHE)
br = br[br.apply(lambda r: all(os.path.exists(f"{CACHE}/{r.case}_{r.lat}{v}.png") for v in ("CC", "MLO")), axis=1)]

ho_csv = [p for p in find("holdout_probs_tta.csv") if "birads-train-v7" in p] or find("holdout_probs_tta.csv")
ho = pd.read_csv(ho_csv[0], dtype={"case": str})[["case", "lat", "birads"]]
log("holdout:", ho_csv[0], len(ho), ho["birads"].value_counts().sort_index().to_dict())
leak_csv = [p for p in find("leak_report.csv") if "birads-train-v7" in p]
leak_cases = set()
if leak_csv:
    lk = pd.read_csv(leak_csv[0])
    leak_cases = set(lk.loc[lk["cos"] >= 0.97, "ext"].map(lambda k: k.split("_")[0]))
log("sizinti olgusu (egitimden cikar):", len(leak_cases))
tr = br[~br["case"].isin(set(ho["case"])) & ~br["case"].isin(leak_cases)]
tr = pd.concat([g.sample(min(len(g), CFG["n_per_class"]), random_state=CFG["seed"])
                for _, g in tr.groupby("birads")], ignore_index=True)
log("yoklama egitim memesi:", len(tr), tr["birads"].value_counts().sort_index().to_dict())
va = ho.reset_index(drop=True)
allb = pd.concat([tr.assign(part="tr"), va.assign(part="va", w=1.0)], ignore_index=True)


class Views(Dataset):
    def __len__(self):
        return len(allb)

    def __getitem__(self, i):
        r = allb.iloc[i]
        ims = [cv2.imread(f"{CACHE}/{r.case}_{r.lat}{v}.png", 0) for v in ("CC", "MLO")]
        return torch.from_numpy(np.stack(ims))  # uint8 (2, H, W)


def balanced(y, pred_fn, p, reps, seed=0):
    rng = np.random.default_rng(seed)
    idx = [np.where(y == k)[0] for k in range(4)]
    m = min(len(i) for i in idx)
    if m == 0:
        return float("nan")
    return float(np.mean([f1_score(y[s], pred_fn(p[s]), labels=range(4), average="macro", zero_division=0)
                          for s in (np.concatenate([rng.choice(i, m, replace=False) for i in idx])
                                    for _ in range(reps))]))


def sinkhorn(p, iters=100):
    w, n = np.ones(p.shape[1]), len(p) / p.shape[1]
    for _ in range(iters):
        q = p * w
        q /= q.sum(1, keepdims=True)
        w *= n / q.sum(0)
    q = p * w
    return q / q.sum(1, keepdims=True)


# ---------- ozellik cikarimi: veri bir kez okunur, tum kodlayicilar ayni batch'te ----------
encs = {}
for name in CFG["models"]:
    try:
        encs[name] = build(name)
        log(name, "hazir, ozellik boyutu", encs[name].num_features)
    except Exception as e:
        log(name, "YUKLENEMEDI, atlaniyor:", repr(e)[:500])
feats = {n: [] for n in encs}
dl = DataLoader(Views(), batch_size=CFG["bs"], num_workers=CFG["workers"])
with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
    for bi, x in enumerate(dl):
        x = x.to(DEV).float() / 255  # (B, 2, H, W)
        B = x.shape[0]
        flat = x.reshape(B * 2, 1, *x.shape[2:])
        for n, enc in encs.items():
            m = MODELS[n]
            fm = enc.forward_features((flat - m["mean"]) / m["std"])  # (2B, C, h, w)
            f = torch.cat([fm.mean((2, 3)), fm.amax((2, 3))], 1).float()  # ortalama + max havuz
            feats[n].append(f.reshape(B, -1).cpu().numpy())  # [cc_avg, cc_max, mlo_avg, mlo_max]
        if bi % 100 == 0:
            log(f"batch {bi}/{len(dl)}")
y_all = allb["birads"].map(CLASSES.index).values
itr, iva = np.where(allb["part"] == "tr")[0], np.where(allb["part"] == "va")[0]


# ---------- lojistik regresyon (C, egitim kisminda olgu bazli 3 katli CV ile) ----------
def probe(X, tag):
    sc = StandardScaler().fit(X[itr])
    Xt, Xv = sc.transform(X[itr]), sc.transform(X[iva])
    groups = allb.loc[itr, "case"].values
    cv = {}
    for C in CFG["Cs"]:
        s = []
        for a, b in GroupKFold(3).split(Xt, y_all[itr], groups):
            clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(Xt[a], y_all[itr][a])
            s.append(f1_score(y_all[itr][b], clf.predict(Xt[b]), average="macro"))
        cv[C] = float(np.mean(s))
    C = max(cv, key=cv.get)
    clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(Xt, y_all[itr])
    p = clf.predict_proba(Xv)
    yv = y_all[iva]
    r = dict(feat=tag, dim=X.shape[1], C=C, cv_f1=round(cv[C], 4),
             holdout_f1=round(f1_score(yv, p.argmax(1), labels=range(4), average="macro"), 4),
             bal_argmax=round(balanced(yv, lambda q: q.argmax(1), p, CFG["reps"]), 4),
             bal_sinkhorn=round(balanced(yv, lambda q: sinkhorn(q).argmax(1), p, CFG["reps"]), 4),
             per_class=f1_score(yv, p.argmax(1), labels=range(4), average=None, zero_division=0).round(3).tolist())
    log(r)
    return r, p


results = []
for n in encs:
    X = np.concatenate(feats[n])
    np.save(f"{OUT}/feat_{n}.npy", X.astype(np.float16))
    d = X.shape[1] // 4
    results.append(probe(np.concatenate([X[:, :d], X[:, 2 * d:3 * d]], 1), f"{n}:avg")[0])
    r, p = probe(X, f"{n}:avg+max")
    results.append(r)
    np.save(f"{OUT}/holdout_probs_{n}.npy", p)
allb.drop(columns=[c for c in ("quad_R", "quad_L") if c in allb]).to_csv(f"{OUT}/rows.csv", index=False)
res = pd.DataFrame(results).sort_values("bal_sinkhorn", ascending=False)
print(res.to_string(index=False))
res.to_csv(f"{OUT}/probe_results.csv", index=False)
json.dump(dict(cfg=CFG, results=results), open(f"{OUT}/result.json", "w"), indent=1)
log("bitti")
