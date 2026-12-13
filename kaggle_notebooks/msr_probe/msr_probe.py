"""MG_EGITIM_1 bolunmus zip'inin ilk parcasini akis halinde acip ic yapisini yazdirir."""
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "stream-unzip"], check=False)

import requests
from stream_unzip import stream_unzip

BASE = "https://acikveri.saglik.gov.tr/Document/Download/"


def chunks(pid):
    with requests.get(BASE + str(pid), stream=True, timeout=120) as r:
        yield from r.iter_content(1 << 20)


n = 0
try:
    for name, size, it in stream_unzip(chunks(302)):
        data = b"".join(it)
        print(name.decode("utf-8", "replace"), size, len(data), data[128:132], flush=True)
        n += 1
        if n >= 25:
            break
except Exception as e:
    print("parca sonu / hata:", repr(e), flush=True)
print("girdi sayisi:", n)
