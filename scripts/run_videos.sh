#!/usr/bin/env bash
# Type 2 on one GPU, from the photos to the finished 8K mp4s:  scripts/run_videos.sh GPU i/n [names, comma separated]
# Several GPUs may work on the same names: each begins with its own shard and then helps with the rest.
# The H3 clips run in the background (93 GB); every finished clip is brought to 8K beside it (40 GB). Can be stopped and started again at any time: finished clips are skipped.
cd /workspace/code/pano_xr
g=$1 shard=$2 only=$3 L=logs/videos_gpu$1.txt
export CUDA_VISIBLE_DEVICES=$g PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
env_flux3/bin/python scripts/pano_video_h3.py --shard $shard --only "$only" > ${L%.txt}_h3.txt 2>&1 & h3=$!
trap "kill $h3 2>/dev/null; exit" INT TERM
while kill -0 $h3 2>/dev/null; do env_flashvsr/bin/python scripts/pano_upscale.py --shard $shard --only "$only" >> $L 2>&1; sleep 30 & wait $!; done
env_flashvsr/bin/python scripts/pano_upscale.py --shard $shard --only "$only" >> $L 2>&1
for f in out/pano_h3/*.json; do grep -q '"ok": false' $f && echo "REFUSED $(basename $f .json)" >> $L; done       # no try passed the checks: no mp4, see README
echo VIDEOS_DONE >> $L
