#!/usr/bin/env bash
# PhysioNet/CinC Challenge 2019 egitim verisini indirir (acik erisim, ~42 MB, 40.336 .psv dosyasi).
# Kaynak: https://physionet.org/content/challenge-2019/1.0.0/
# Kullanim (proje kokunden): bash scripts/download_data.sh
# Yarida kalirsa tekrar calistirin: mevcut dosyalar atlanir.
set -euo pipefail
BASE="https://physionet.org/files/challenge-2019/1.0.0"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RAW="$ROOT/data/raw"
mkdir -p "$RAW"
cd "$RAW"
curl -sSfL "$BASE/LICENSE.txt" -o LICENSE.txt
for SET in training_setA training_setB; do
  mkdir -p "$SET"
  ( cd "$SET"
    # Windows'taki curl MSYS yollarini cevirmedigi icin cikti yollari goreli tutulur.
    curl -sSfL "$BASE/training/$SET/" | grep -o -E 'href="p[0-9]+\.psv"' | sed -E 's/href="(.*)"/\1/' \
      | while read -r f; do
          [ -s "$f" ] && continue
          printf 'url = "%s/training/%s/%s"\noutput = "%s"\n' "$BASE" "$SET" "$f" "$f"
        done > ../_list.cfg
    echo "$SET: $(grep -c '^url' ../_list.cfg || true) dosya indirilecek"
    if [ -s ../_list.cfg ]; then
      curl -sSfL --retry 5 --retry-delay 2 --parallel --parallel-max 32 -K ../_list.cfg || true
    fi
    rm -f ../_list.cfg
  )
done
# Butunluk kontrolu: PhysioNet SHA256SUMS.txt egitim dosyalarini icermiyor; bunun yerine
# dosya sayisi (A: 20336, B: 20000) ve bos/kesik dosya kontrolu yapilir.
nA=$(ls training_setA | wc -l); nB=$(ls training_setB | wc -l)
nEmpty=$(find training_setA training_setB -name '*.psv' -size -100c | wc -l)
echo "A=$nA (beklenen 20336)  B=$nB (beklenen 20000)  bos/kucuk dosya=$nEmpty"
if [ "$nA" -eq 20336 ] && [ "$nB" -eq 20000 ] && [ "$nEmpty" -eq 0 ]; then
  echo "Indirme kontrolu: TAMAM"
else
  echo "Eksik dosya var: betigi tekrar calistirin."; exit 1
fi
