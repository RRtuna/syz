"""pseudo.csv'yi train.py'ye gomup Kaggle'a gonderilecek tek dosyalik klasor uretir (Kaggle script kernel yalniz code_file yukler).
  python build_v11.py pseudo.csv <cikti_klasoru>"""
import json, os, shutil, sys
csv, out = sys.argv[1], sys.argv[2]
here = os.path.dirname(os.path.abspath(__file__))
os.makedirs(out, exist_ok=True)
s = open(f"{here}/train.py").read()
marker = [l for l in s.splitlines() if l.startswith("PSEUDO_CSV = ")][0]
s = s.replace(marker, "PSEUDO_CSV = " + repr(open(csv).read()), 1)
open(f"{out}/train.py", "w").write(s)
shutil.copy(f"{here}/kernel-metadata.json", f"{out}/kernel-metadata.json")
print("gomuldu:", open(csv).read().count("\n") - 1, "satir ->", out)
