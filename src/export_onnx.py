"""model.pt -> model.onnx (opset 17) [+ istege bagli INT8 dinamik quantization].

Kullanim:
  python src/export_onnx.py --ckpt model.pt --config config.json --out models/v22/
  python src/export_onnx.py --ckpt model.pt --backbone efficientnet_b2 --pool gap --out models/v3/

--config verilirse backbone / size / pool oradan okunur (egitim kernel'inin yazdigi config.json) ve ayni klasore
kopyalanir; infer.py normalizasyonu ve sinif carpanlarini oradan okur.
Mimari egitim kernel'lerindeki Net ile ayni olmali:
  pool="gap"          v1-v14: iki gorunumun GAP ozellikleri birlestirilir (train_v3 ... train_v8)
  pool="gap+attnmil"  v15+  : GAP + iki gorunumun ortak kapili dikkat-MIL havuzu (train_v20 ... train_v23)
INT8 varsayilan KAPALI: v6'da FP32'ye gore 0,2'ye varan olasilik farki olculdu (infer.py basligi).
"""
import argparse
import json
import os
import shutil

import timm
import torch
import torch.nn as nn


class Net(nn.Module):
    def __init__(self, name, pool="gap"):
        super().__init__()
        self.pool = pool
        mil = pool == "gap+attnmil"
        self.enc = timm.create_model(name, pretrained=False, in_chans=1, num_classes=0,
                                     **({"global_pool": ""} if mil else {}))
        d = self.enc.num_features
        if mil:
            self.attn = nn.ModuleDict(dict(V=nn.Linear(d, 256), U=nn.Linear(d, 256), w=nn.Linear(256, 1)))
        self.head = nn.Sequential(nn.Linear((3 if mil else 2) * d, 512), nn.GELU(), nn.Dropout(0.3), nn.Linear(512, 4))

    def forward(self, cc, mlo):
        b = cc.shape[0]
        if self.pool != "gap+attnmil":
            f = self.enc(torch.cat([cc, mlo]))
            return self.head(torch.cat([f[:b], f[b:]], 1)).softmax(1)
        fm = self.enc(torch.cat([cc, mlo]))  # (2b, C, h, w)
        g = fm.mean((2, 3))
        t = fm.flatten(2).transpose(1, 2)  # (2b, hw, C)
        t = torch.cat([t[:b], t[b:]], 1)  # (b, 2hw, C): CC + MLO jetonlari tek torba
        a = self.attn["w"](torch.tanh(self.attn["V"](t)) * torch.sigmoid(self.attn["U"](t)))
        m = (a.softmax(1) * t).sum(1)
        return self.head(torch.cat([g[:b], g[b:], m], 1)).softmax(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", help="egitim kernel'inin yazdigi config.json")
    ap.add_argument("--backbone", default="efficientnet_b2")
    ap.add_argument("--pool", default="gap", choices=["gap", "gap+attnmil"])
    ap.add_argument("--size", default="1024,512")
    ap.add_argument("--out", default="models")
    ap.add_argument("--int8", action="store_true", help="ek olarak model_int8.onnx yaz (dogrulugu olcmeden kullanma)")
    a = ap.parse_args()
    H, W = map(int, a.size.split(","))
    backbone, pool = a.backbone, a.pool
    if a.config:
        cfg = json.load(open(a.config))
        backbone, pool = cfg.get("backbone", backbone), cfg.get("pool", pool)
        H, W = cfg.get("size", (H, W))
    os.makedirs(a.out, exist_ok=True)
    m = Net(backbone, pool)
    m.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=True))
    m.eval()
    x = torch.zeros(1, 1, H, W)
    fp32 = os.path.join(a.out, "model.onnx")
    # dynamo=False: klasik TorchScript exporter (yeni exporter onnxscript ister, dynamic_axes'ta sorunlu)
    torch.onnx.export(m, (x, x), fp32, opset_version=17, dynamo=False, input_names=["cc", "mlo"], output_names=["prob"],
                      dynamic_axes={"cc": {0: "b"}, "mlo": {0: "b"}, "prob": {0: "b"}})
    cfg_out = os.path.join(a.out, "config.json")
    if a.config and os.path.abspath(a.config) != os.path.abspath(cfg_out):
        shutil.copy(a.config, cfg_out)
    elif not a.config:  # v1-v5: ImageNet baslangici, egitimde (x - 0.5) / 0.25
        json.dump(dict(backbone=backbone, size=[H, W], mean=0.5, std=0.25, pool=pool), open(cfg_out, "w"), indent=1)
    print("yazildi:", fp32, f"({backbone}, {pool}, {H}x{W})")
    if a.int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        quantize_dynamic(fp32, os.path.join(a.out, "model_int8.onnx"), weight_type=QuantType.QInt8)
        print("yazildi:", os.path.join(a.out, "model_int8.onnx"))
