"""Sizinti olgu listesini (leak_report.csv, cos>=0.97) train.py'ye gomer; yarisma verisi eklenmemis hesap icin
yarisma kaynagini metadata'dan cikarir.  python build_v15.py leak_report.csv <cikti_klasoru> <hesap> [onbellek_kernel, ör. conisinsvemia/birads-cache-v5n]"""
import json, os, shutil, sys
import pandas as pd
rep, out, owner = sys.argv[1], sys.argv[2], sys.argv[3]
here = os.path.dirname(os.path.abspath(__file__))
d = pd.read_csv(rep)
cases = sorted(set(d.loc[d["cos"] >= 0.97, "ext"].str.split("_").str[0]))
os.makedirs(out, exist_ok=True)
s = open(f"{here}/train.py").read()
assert s.count("LEAK_CASES = None") == 1
s = s.replace("LEAK_CASES = None", "LEAK_CASES = " + repr(cases), 1)
open(f"{out}/train.py", "w").write(s)
m = json.load(open(f"{here}/kernel-metadata.json"))
m["id"] = f"{owner}/" + m["id"].split("/")[1]
m["competition_sources"] = []
if len(sys.argv) > 4:  # tunaispir onbellekleri yarisma goruntusu icerir ve private olacak -> yeni hesabin temiz onbellegi
    m["kernel_sources"] = [k for k in m["kernel_sources"] if "birads-cache" not in k] + [sys.argv[4]]
json.dump(m, open(f"{out}/kernel-metadata.json", "w"), indent=2)
print("gomuldu:", len(cases), "olgu ->", out, m["id"])
