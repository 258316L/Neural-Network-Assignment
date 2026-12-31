#!/usr/bin/env bash
# Run from the folder that holds this script and prepare_movi.py
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
[ -d steve ] || git clone -b evaluate https://github.com/singhgautam/steve
python "$HERE/prepare_movi.py" --out "$HERE/data"
cd steve
python train.py --data_path "$HERE/data/train/*" --log_path "$HERE/logs" \
  --image_size 64 --num_slots 11 --batch_size 24 --epochs 130 \
  --lr_warmup_steps 5000 --tau_steps 10000
CKPT=$(ls "$HERE"/logs/*/best_model.pt | sort | tail -n 1)
python eval_fgari_video.py --data_path "$HERE/data/eval/*" --trained_model_paths "$CKPT" \
  --image_size 64 --num_slots 11 --data_num_segs_per_frame 11
