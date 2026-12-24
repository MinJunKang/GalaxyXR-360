#!/usr/bin/env bash
set -e
cd /workspace/code/pano_xr; mkdir -p logs; E=env_cube/bin
[ -x $E/python ] || ${CONDA:-/opt/conda/bin/conda} create -y -p $PWD/env_cube python=3.10 > logs/env_cube.txt 2>&1
$E/pip install -r setup/requirements_cubecomposer.txt > logs/env_cube2.txt 2>&1
$E/pip install imageio-ffmpeg opencv-python-headless >> logs/env_cube2.txt 2>&1
echo ENV_DONE
