#!/usr/bin/env bash
# Fetch the third-party datasets (all CC BY 4.0) unchanged into data/open_raw/.
# Cite the original records when you use them (see data/open_raw/SOURCES.md).
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)/data/open_raw"
mkdir -p "$D/agmos2" "$D/hfox" "$D/perovskite"
# Ag/MoS2/Au memristor I-V - Marraccini, doi:10.5281/zenodo.17481788
curl -fsSL -o "$D/agmos2/ReRAM-IVcharacteristic.xlsx" \
  "https://zenodo.org/records/17481788/files/ReRAM-IVcharacteristic.xlsx?download=1"
# Forming-free HfOx memristors - Hua et al., doi:10.4121/006465f2-1fed-4062-8bd7-28e290459b3b.v1
curl -fsSL -o "$D/hfox/10_cycles.csv" \
  "https://data.4tu.nl/file/006465f2-1fed-4062-8bd7-28e290459b3b/fa3fab86-4e63-40ce-b39d-6301b04f0a2d"
# Volatile MAPbBr3 perovskite cells - Gonzales, Bou, Guerrero, Bisquert, doi:10.5281/zenodo.12656947
curl -fsSL -o "$D/perovskite/pkg.rar" \
  "https://zenodo.org/records/12656947/files/Replication%20Package.rar?download=1"
( cd "$D" && sha256sum -c - <<SUMS
056844889796407e1c059e6e85c0b56429d22bffef91bb242706590618c14176  agmos2/ReRAM-IVcharacteristic.xlsx
537890e939545256b95fb10e6cce081c8eae6c0c2d8a76eacdf198689aeda847  hfox/10_cycles.csv
1eb5cb4dff1d7a5cd83a45553a78c197f548a29bf1eb23116bbc69e936d1ffb0  perovskite/pkg.rar
SUMS
)
# the perovskite archive is RAR5: bsdtar if present, otherwise libarchive via ctypes
rm -rf "$D/perovskite/extracted" && mkdir -p "$D/perovskite/extracted"
if command -v bsdtar >/dev/null; then
  bsdtar -xf "$D/perovskite/pkg.rar" -C "$D/perovskite/extracted"
else
  python3 -I "$(dirname "$D")/../code/extract_archive.py" "$D/perovskite/pkg.rar" "$D/perovskite/extracted"
fi
echo "done: $(ls "$D"/agmos2 "$D"/hfox "$D"/perovskite)"
