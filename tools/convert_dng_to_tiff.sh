#!/bin/bash
# Convert iPhone ProRAW DNG files to 16-bit TIFF with macOS's own RAW engine (sips),
# for the case where LibRaw/rawpy cannot read them (e.g. JPEG-XL compressed ProRAW).
# Note: Apple's conversion applies its own tone processing; prefer setting
# Settings > Camera > Formats > ProRAW to "JPEG Lossless (Most Compatible)" so rawpy can read the DNGs.
# Usage: tools/convert_dng_to_tiff.sh data/runs/A-2-250/IPHONE
set -e
dir="$1"
out="${dir}_tiff"
mkdir -p "$out"
for f in "$dir"/*.DNG "$dir"/*.dng; do
  [ -e "$f" ] || continue
  sips -s format tiff -s formatOptions 16 "$f" --out "$out/$(basename "${f%.*}").tif" >/dev/null
done
echo "Wrote TIFFs to $out (use this folder instead; keep the same names for calibration and runs)"
