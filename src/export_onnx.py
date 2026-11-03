"""model.pt -> model.onnx (opset 17) + INT8 dinamik quantization.

Kullanim: python src/export_onnx.py --ckpt model.pt --backbone efficientnet_b2 --out models/
Model mimarisi train_body.py'deki Net ile ayni olmali.
"""
import argparse
import os

import timm
import torch
import torch.nn as nn


class Net(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.enc = timm.create_model(name, pretrained=False, in_chans=1, num_classes=0)
        d = self.enc.num_features
        self.head = nn.Sequential(nn.Linear(2 * d, 512), nn.GELU(), nn.Dropout(0.3), nn.Linear(512, 4))

    def forward(self, cc, mlo):
        b = cc.shape[0]
        f = self.enc(torch.cat([cc, mlo]))
        return self.head(torch.cat([f[:b], f[b:]], 1)).softmax(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--backbone", default="efficientnet_b2")
    ap.add_argument("--size", default="1024,512")
    ap.add_argument("--out", default="models")
    a = ap.parse_args()
    H, W = map(int, a.size.split(","))
    os.makedirs(a.out, exist_ok=True)
    m = Net(a.backbone)
    m.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=True))
    m.eval()
    x = torch.zeros(1, 1, H, W)
    fp32 = os.path.join(a.out, "model.onnx")
    # dynamo=False: klasik TorchScript exporter (yeni exporter onnxscript ister, dynamic_axes'ta sorunlu)
    torch.onnx.export(m, (x, x), fp32, opset_version=17, dynamo=False, input_names=["cc", "mlo"], output_names=["prob"],
                      dynamic_axes={"cc": {0: "b"}, "mlo": {0: "b"}, "prob": {0: "b"}})
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(fp32, os.path.join(a.out, "model_int8.onnx"), weight_type=QuantType.QInt8)
    print("yazildi:", fp32, "ve model_int8.onnx")
