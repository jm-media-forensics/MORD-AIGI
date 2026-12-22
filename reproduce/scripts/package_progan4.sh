#!/usr/bin/env bash
# Package only the four ProGAN classes used to train the UFD/Self-Synthesis model.
# Run on server 29; the original dataset is read but never modified.
set -euo pipefail

DATASETS=${DATASETS:-$HOME/workspace/NPR-DeepfakeDetection-main2/datasets}
OUT_DIR=${OUT_DIR:-$HOME/reviewcode/exports}
NAME=progan4_train_val_20261025.zip
mkdir -p "$OUT_DIR"

for split in train val; do
  for cls in car cat chair horse; do
    test -d "$DATASETS/ForenSynths_train_val/$split/$cls/0_real"
    test -d "$DATASETS/ForenSynths_train_val/$split/$cls/1_fake"
  done
done

if [ -e "$OUT_DIR/$NAME" ]; then
  echo "Archive already exists: $OUT_DIR/$NAME" >&2
  exit 1
fi
if [ -e "$OUT_DIR/$NAME.partial.zip" ]; then
  echo "Incomplete archive exists: $OUT_DIR/$NAME.partial.zip" >&2
  exit 1
fi

cd "$DATASETS"
nice -n 15 ionice -c3 zip -0 -q -r "$OUT_DIR/$NAME.partial.zip" \
  ForenSynths_train_val/train/{car,cat,chair,horse} \
  ForenSynths_train_val/val/{car,cat,chair,horse}
nice -n 15 ionice -c3 unzip -tqq "$OUT_DIR/$NAME.partial.zip"
mv "$OUT_DIR/$NAME.partial.zip" "$OUT_DIR/$NAME"
cd "$OUT_DIR"
nice -n 15 ionice -c3 sha256sum "$NAME" > "$NAME.sha256"
printf 'Archive: %s\n' "$OUT_DIR/$NAME"
stat -c 'Size: %s bytes' "$NAME"
cat "$NAME.sha256"
