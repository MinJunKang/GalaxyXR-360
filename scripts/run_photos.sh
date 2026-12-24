#!/usr/bin/env bash
# Type 1 on one GPU, from the new panoramas to the finished 8K mp4s:  scripts/run_photos.sh GPU [names, comma separated]
# The 8K photos and the 60 s sounds are made side by side, then every photo gets its sound. Can be stopped and started again at any time: finished files are skipped. Several GPUs: give each its own names.
cd /workspace/code/pano_xr
only=$2 L=logs/photos_gpu$1
export CUDA_VISIBLE_DEVICES=$1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
env_flux3/bin/python scripts/pano_photo8k.py --only "$only" > ${L}_8k.txt 2>&1 & a=$!
env_flux3/bin/python scripts/sound_ltx.py --tries 3 --only "$only" > ${L}_sound.txt 2>&1 & b=$!
trap "kill $a $b 2>/dev/null; exit" INT TERM
while kill -0 $a 2>/dev/null || kill -0 $b 2>/dev/null; do env_flux3/bin/python scripts/photo8k_sound.py --all --only "$only" >> $L.txt 2>&1; sleep 300 & wait $!; done
env_flux3/bin/python scripts/photo8k_sound.py --all --only "$only" >> $L.txt 2>&1
echo PHOTOS_DONE >> $L.txt
