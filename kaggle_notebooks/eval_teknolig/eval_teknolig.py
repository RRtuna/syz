"""Temiz paketi (v17+v18+v22) alphanzcan/teknolig-birads (1300 etiketli ornek) uzerinde olcer.
Ayrica sizinti kontrolu: her ornegin CC/MLO kucuk resmini egitim onbellegiyle (birads-cache-v5, yarisma
goruntuleri haric) karsilastirir; cos>=0.97 ornekleri ayri raporlar (ezber -> iyimser skor)."""
import glob, os, subprocess, sys, time, json
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnxruntime"], check=False)
import cv2, numpy as np, pandas as pd
from multiprocessing.pool import ThreadPool
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
t0 = time.time(); log = lambda *a: print(f"[{(time.time()-t0)/60:6.1f} dk]", *a, flush=True)
f = lambda pat: sorted(glob.glob(f"/kaggle/input/**/{pat}", recursive=True))
PK = os.path.dirname(f("birads_temiz_v17v18v22/infer.py")[0]); TEST = os.path.dirname(f("test/sample_0001")[0])
LAB = [p for p in f("sample_submission.csv") if "teknolig" in p][0]
log("paket", PK, "| test", TEST, "| etiket", LAB)
sys.path.insert(0, PK); sys.path.insert(0, PK + "/src")
from preprocess import preprocess
y = pd.read_csv(LAB).set_index("sample_id")["birads"]
ids = sorted(os.listdir(TEST)); log(len(ids), "ornek", y.value_counts().to_dict())
# --- sizinti ---
def th(img):
    t = cv2.resize(img, (32, 64), interpolation=cv2.INTER_AREA).astype(np.float32).ravel(); t -= t.mean()
    return t / (np.linalg.norm(t) + 1e-6)
cache = [p for p in f("cache/*.png") if not os.path.basename(p).startswith("comp_")]
log("egitim onbellegi", len(cache))
with ThreadPool(os.cpu_count()) as pool:
    E = np.stack(pool.map(lambda p: th(cv2.imread(p, 0)), cache, chunksize=256))
    q = [(s, v) for s in ids for v in ("CC", "MLO")]
    Q = np.stack(pool.map(lambda sv: th(preprocess(f"{TEST}/{sv[0]}/{sv[1]}.png", (1024, 512))), q, chunksize=16))
S = Q @ E.T; j = S.argmax(1); best = S.max(1)
lk = pd.DataFrame(dict(sample_id=[a for a, _ in q], view=[b for _, b in q], cos=best, match=[os.path.basename(cache[i]) for i in j]))
lk.to_csv("leak_teknolig.csv", index=False)
mx = lk.groupby("sample_id")["cos"].max()
log("sizinti cos>=0.97 ornek:", int((mx >= 0.97).sum()), "| p50/p90:", np.percentile(mx, [50, 90]).round(3).tolist())
# --- tahmin ---
subprocess.run([sys.executable, f"{PK}/infer.py", "--images", TEST, "--out", "pred.csv", "--denge", "evet"], check=True)
P = np.load("pred_probs.npy"); pr = pd.read_csv("pred.csv").set_index("sample_id")["birads"]
C = np.array([1, 2, 4, 5])
def rep(name, idx):
    yt, yp = y.loc[idx].values, pr.loc[idx].values
    log(f"{name}: n={len(idx)} macroF1 {f1_score(yt, yp, average='macro'):.4f} acc {accuracy_score(yt, yp):.4f} "
        f"sinif {f1_score(yt, yp, labels=C, average=None).round(3).tolist()}")
    print(pd.DataFrame(confusion_matrix(yt, yp, labels=C), index=C, columns=C))
rep("HEPSI (Sinkhorn)", ids)
rep("sizintisiz (cos<0.97)", [s for s in ids if mx[s] < 0.97])
rep("sizintili (cos>=0.97)", [s for s in ids if mx[s] >= 0.97])
am = pd.Series(C[P.argmax(1)], index=pd.read_csv("pred.csv")["sample_id"])
log("argmax (dengesiz) macroF1", round(f1_score(y.loc[am.index], am, average="macro"), 4))
log("bitti")
