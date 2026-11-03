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
