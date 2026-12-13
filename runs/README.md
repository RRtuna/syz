# Eğitim koşularının küçük çıktıları

Kaggle kernel çıktılarından indirilen `result.json`, `config.json`, `holdout_probs*.csv` (MSR holdout, ensemble için),
`test_probs*.npy` (800 yarışma testi, kendi tahminimiz; PL için) ve loglar. Model ağırlıkları burada YOK.

- v6–v8: `tunaispir` hesabı (ağırlıklar o hesabın kernel çıktılarında).
- v9–v14: `veyselispir` hesabı; hesaba erişim 5 Kasım ~17:00 UTC'de kayboldu → **ağırlıkları (model.pt) kayıp**,
  yalnız buradaki olasılıklar var (holdout analizi ve PL için kullanılabilir, final CPU çıkarımında kullanılamaz).
- `leak_cases_cos097.txt`: v13 sızıntı kontrolündeki cos≥0,97 olgular (606; yalnız olgu kimliği, test eşlemesi yok).
- v1–v4, v23, `probe_v1`: `result.json` / `config.json` doğrudan `tunaispir/birads-*` kernel çıktılarından (13 Aralık).
  v1–v4 holdout'u rastgele (hash'e bağlı değil), v6+ ile karşılaştırılamaz. v23 geçersiz (teknolig etiketleri şablon).
