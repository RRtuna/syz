#!/usr/bin/env bash
# Bir eğitim klasörünü (varsayılan train_v9) takım arkadaşının Kaggle hesabında başlatır.
# Kullanım: ARKADAS=<kaggle_kullanici_adi> KAGGLE_KEY_ARKADAS=<token, ortam degiskeni olarak> ./arkadas_hesap.sh [klasor]
# Onkosul: tunaispir'in veri/onbellek kernel'leri arkadasla paylasilmis (collaborator) ve arkadas yarismaya katilmis olmali.
set -euo pipefail
KL="${1:-train_v9}"
: "${ARKADAS:?ARKADAS (kaggle kullanici adi) gerekli}"
: "${KAGGLE_KEY_ARKADAS:?KAGGLE_KEY_ARKADAS ortam degiskeni gerekli (tokeni koda yazma)}"
DIR="$(cd "$(dirname "$0")" && pwd)"
TMP="$(mktemp -d)"
cp -L "$DIR/$KL/"* "$TMP/"
python3 - "$TMP/kernel-metadata.json" "$ARKADAS" <<'PY'
import json, sys
p, u = sys.argv[1], sys.argv[2]
m = json.load(open(p))
m["id"] = u + "/" + m["id"].split("/", 1)[1]   # kernel arkadasin hesabinda; kernel_sources tunaispir'de kalir
json.dump(m, open(p, "w"), indent=2)
print("id ->", m["id"], "| girdiler:", m["kernel_sources"])
PY
export KAGGLE_API_TOKEN="$KAGGLE_KEY_ARKADAS"
unset KAGGLE_USERNAME KAGGLE_KEY
kaggle kernels push -p "$TMP"
echo "Durum: KAGGLE_API_TOKEN=\$KAGGLE_KEY_ARKADAS kaggle kernels status $ARKADAS/$(python3 -c "import json;print(json.load(open('$TMP/kernel-metadata.json'))['id'].split('/')[1])")"
