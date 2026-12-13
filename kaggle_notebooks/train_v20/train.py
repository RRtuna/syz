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
           holdout=0.1, seed=42, train_seed=42, pl_oversample=3.0, use_inbreast=bool(os.environ.get("USE_INBREAST")), pool="gap+attnmil", reliable2=True, leak_cos=0.97, workers=4,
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
# v20: v15 + yalniz guvenilir (tarafi bilinen) BI-RADS 2 egitimde (reliable2); v15 ile A/B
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
LEAK_CASES = ['822670226', '822670259', '822670264', '822670265', '822670287', '822670355', '822670359', '822670470', '822671025', '822671064', '822671144', '822671149', '822671152', '822671153', '822671164', '822671175', '822671183', '822671190', '822671197', '822671206', '822688076', '822688092', '822688164', '822688201', '822688207', '822688210', '822688222', '822688242', '822688252', '822688261', '822688301', '822688426', '822688455', '822688471', '822688493', '822688512', '822688513', '822688518', '822688531', '822688536', '822688542', '822688546', '822688547', '822688559', '822688567', '822688588', '822688624', '822688626', '822688627', '822688650', '822688652', '822688675', '822688746', '822688749', '822688772', '822688774', '822688779', '822688792', '822688797', '822688825', '822688836', '822688850', '822688852', '822688886', '822688887', '822688915', '822688918', '822688930', '822688931', '822688939', '822688947', '822688971', '822688987', '822688991', '822688998', '822689033', '822689036', '822689058', '822689067', '822689085', '822689095', '822689112', '822689169', '822689185', '822689187', '822689191', '822696319', '822696353', '822696355', '822696357', '822696373', '822696374', '822696377', '822696380', '822696389', '822696396', '822696409', '822696422', '822696439', '822696449', '822696465', '822696469', '822696472', '822696485', '822696491', '822696492', '822696686', '822696712', '822696743', '822696850', '822696882', '822696935', '822696949', '822697045', '822697063', '822697068', '822697076', '822697105', '822697106', '822697123', '822697133', '822697139', '822697145', '822697189', '822697200', '822697217', '822697248', '822697254', '822697257', '822697269', '822697271', '822702667', '822702670', '822702672', '822702673', '822702682', '822702684', '822702688', '822702696', '822702701', '822702704', '822702705', '822702709', '822702713', '822702714', '822702715', '822702719', '822702720', '822702725', '822702727', '822702730', '822702734', '822702743', '822702746', '822702748', '822702752', '822702753', '822702754', '822702765', '822702767', '822702771', '822702782', '822702786', '822702789', '822702798', '822702802', '822702812', '822702814', '822702817', '822702820', '822702822', '822702833', '822702836', '822702846', '822702848', '822702849', '822702855', '822702856', '822702859', '822702882', '822702891', '822702908', '822702916', '822702928', '822702938', '822702944', '822702945', '822702953', '822702961', '822702965', '822702968', '822702987', '822702991', '822702994', '822703012', '822703013', '822703014', '822703016', '822703022', '822703035', '822703036', '822703037', '822703038', '822703042', '822703045', '822703054', '822703055', '822703060', '822703066', '822703070', '822703071', '822703074', '822703076', '822703083', '822703089', '822703093', '822703103', '822703104', '822703111', '822703115', '822703123', '822703128', '822703132', '822703144', '822703150', '822703171', '822703186', '822703187', '822703208', '822703217', '822703222', '822703228', '822703244', '822703247', '822703268', '822703269', '822703270', '822703280', '822703281', '822703284', '822703290', '822703316', '822703318', '822703324', '822703334', '822703342', '822703344', '822703345', '822703351', '822703354', '822703356', '822703359', '822703374', '822703376', '822703377', '822703381', '822703387', '822703396', '822703400', '822703406', '822703408', '822703411', '822703413', '822703424', '822703439', '822703444', '822703453', '822703458', '822703466', '822703477', '822703508', '825890485', '825890502', '825890571', '825895761', '825895762', '825895776', '825895802', '825895809', '825895810', '825895832', '825895851', '825895882', '836162848', '836162875', '836162993', '836163008', '836163013', '836163020', '836163021', '836163063', '836163077', '836163089', '836163722', '836179560', '836179562', '836179566', '836179568', '836179631', '836179735', '836179744', '836179821', '836179826', '836179838', '836180048', '836180278', '836180505', '836180564', '836187267', '836193975', '836193977', '836194091', '836194102', '836194106', '836194109', '836194140', '836194273', '836194300', '836194388', '836194390', '836194395', '836194417', '836194421', '836194424', '836194425', '836194440', '845280421', '845280424', '845280433', '845280436', '845280457', '845280462', '845280472', '845280482', '845280485', '845280491', '845280507', '845280515', '845280557', '845280558', '845280563', '845280567', '845280584', '845280596', '845280601', '845280607', '845280612', '845280630', '845280640', '845280651', '845280659', '845280667', '845280683', '845280696', '845280701', '845280749', '845280752', '845280761', '845280773', '845280775', '845280777', '845280785', '845280787', '845280810', '845280888', '845280907', '845280918', '845280926', '845280949', '845280952', '845280966', '845280967', '845280971', '845280998', '845281005', '845281024', '845281030', '845281031', '845281034', '845281056', '845281065', '845281111', '845281114', '845281125', '845281137', '845281138', '845281151', '845281187', '845281196', '845281212', '845281216', '845281224', '845281227', '845281229', '845281232', '845281267', '845281269', '845281281', '845281303', '845281324', '845281354', '845281368', '845281379', '845281399', '845281413', '845281433', '845281451', '845281483', '845281501', '845281544', '845281569', '845281595', '845281618', '845281641', '845281650', '845281651', '845281652', '845281677', '845281718', '845281760', '845281827', '845281831', '845281864', '845281892', '845281894', '845281920', '845281960', '845281972', '845281999', '845282006', '845282046', '845282066', '845282077', '845282081', '845282093', '845282095', '845282100', '845282118', '845282123', '845282127', '845282128', '845282130', '845282142', '845282157', '845282195', '845282233', '845282242', '845282251', '845282262', '845282268', '845282275', '845282282', '845282304', '845282319', '845282335', '845282346', '845282350', '845282351', '845282358', '845282361', '845282374', '845282391', '845282397', '845282406', '845282422', '845282424', '845282443', '845282450', '845282456', '845282477', '845282481', '845282495', '845282500', '845282503', '845282514', '845282528', '845282616', '845282651', '845282656', '845282712', '845282715', '845282728', '845282732', '845282767', '845282777', '845282781', '845282803', '845282830', '845282843', '845282891', '845282894', '845282902', '845282908', '845282956', '845282971', '845282998', '845283016', '845283031', '845283085', '845283148', '845283152', '845283160', '845283170', '845283179', '845283180', '845283204', '845283219', '845283220', '845283265', '845283271', '845283276', '845283282', '845283321', '845283349', '845283367', '845283426', '845283429', '845283460', '845283487', '845283499', '845283510', '845283515', '845283524', '845283596', '845283630', '845283703', '845283715', '845283743', '845283760', '845283809', '845283824', '845283830', '845283839', '845283840', '845283893', '845283924', '845283925', '845283940', '845283941', '845283991', '845284008', '845284034', '845284040', '845284046', '845284048', '845284068', '845284070', '845284085', '845284097', '845284112', '845284173', '845284177', '845284240', '845284273', '845284276', '845284296', '845284331', '845284357', '845284391', '845284416', '845284438', '845284475', '845284477', '845284524', '845284527', '845284533', '845284537', '845284541', '845284553', '845284556', '845284560', '845284569', '845284572', '845284574', '845284595', '845284598', '845284599', '845284605', '845284614', '845284624', '845284630', '845284634', '845284653', '845284660', '845284699', '845284700', '845284809', '845284856', '845284859', '845284886', '845284943', '845284947', '845284965', '845284986', '845285129', '845285230', '845285413', '845285670', '845285700', '845285709', '845285766', '845285773', '845285795', '845285904', '845285916', '845285982']  # build_v15.py gomer (MSR/harici olgu kimlikleri; yarisma goruntusu icermez)
_sp = find("sample_submission.csv")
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
            sel = {s: 1.0 for s in side} if side else {"L": 0.5, "R": 0.5}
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


extra = pd.DataFrame(add_lumina() + add_mammomx() + add_inbreast())
if len(extra):
    log("ek kaynaklar:", extra.groupby(["src", "birads"]).size().unstack(fill_value=0).to_dict("index"))
    for r in extra.itertuples():
        src[r.cc], src[r.mlo] = r.p_cc, r.p_mlo
        key2case[r.cc] = key2case[r.mlo] = r.case
    br = pd.concat([br, extra.drop(columns=["p_cc", "p_mlo"])], ignore_index=True)
src.update(comp_imgs)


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
    ek = [k for k in thumbs if not k.startswith("comp_") and thumbs[k] is not None]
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
    if CFG.get("reliable2"):  # v20: tarafi bilinmeyen MSR BI-RADS 2 memeleri (w=0,5) egitimden cikar; holdout ayni kalir
        amb = (tr["src"] == "msr") & (tr["birads"] == 2) & (tr["w"] < 1)
        tr = tr[~amb].reset_index(drop=True)
        # iki tarafinda kadran olan 4/5 olgusu: iki memeye de olgu etiketi (en yuksek) yaziliyor -> meme duzeyinde
        # guvenilmez (biri daha dusuk kategoride olabilir) -> cikar
        n2 = tr[tr["src"] == "msr"].groupby("case")["lat"].transform("nunique")
        bil = (tr["src"] == "msr") & tr["birads"].isin([4, 5]) & (n2.reindex(tr.index).fillna(1) > 1)
        tr = tr[~bil].reset_index(drop=True)
        log("iki tarafli 4/5:", int(bil.sum()), "meme cikarildi")
        log("guvenilir BI-RADS 2: belirsiz", int(amb.sum()), "meme cikarildi; egitim sinif 2 kaynaklari:",
            tr.loc[tr["birads"] == 2, "src"].value_counts().to_dict())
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
            return self.load(r["cc"]), self.load(r["mlo"]), y, float(r.get("w", 1.0))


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
            for cc, mlo, _, _ in dl:
                cc, mlo = cc.to(DEV), mlo.to(DEV)
                p = model(cc, mlo).float().softmax(1)
                if tta:
                    p = (p + model(cc.flip(2), mlo.flip(2)).float().softmax(1)) / 2
                out.append(p.cpu())
        return torch.cat(out).numpy()


    def macro_f1(y, p, mult=None):
        pred = (p * (mult if mult is not None else 1)).argmax(1)
        return f1_score(y, pred, labels=range(4), average="macro", zero_division=0)


    cls_n = tr["birads"].map(tr["birads"].value_counts())
    sampler = WeightedRandomSampler(torch.tensor((1.0 / cls_n).values * tr["w"].values * tr["sw"].values), len(tr), replacement=True)
    dl = DataLoader(TwoView(tr, True), batch_size=CFG["bs"], sampler=sampler, num_workers=CFG["workers"],
                    drop_last=True, pin_memory=True, persistent_workers=CFG["workers"] > 0)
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
        for cc, mlo, y, w in dl:
            cc, mlo, y, w = cc.to(DEV), mlo.to(DEV), y.to(DEV), w.to(DEV).float()
            with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
                loss = (F.cross_entropy(net(cc, mlo), y, reduction="none", label_smoothing=0.05) * w).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item() * len(y); n += len(y)
        pv = predict(net, va, tta=False)
        f1 = macro_f1(yv, pv)
        per = f1_score(yv, pv.argmax(1), labels=range(4), average=None, zero_division=0).round(3).tolist()
        hist.append(dict(ep=ep, loss=tl / n, f1=f1, per=per))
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

