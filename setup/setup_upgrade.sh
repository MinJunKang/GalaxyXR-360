#!/usr/bin/env bash
# code and environments of the 12/24 models: env_iris (360 images), env_flashvsr (8K video); H3, LTX-2.3 and Kandinsky ImageSR run in env_flux3
# after setup_flux3.sh and setup_foley.sh (CLAP checks the sounds in env_foley); needs conda, uv and nvcc
set -e
cd /workspace/code/pano_xr; mkdir -p logs out model-cache; CONDA=${CONDA:-/opt/conda/bin/conda}
[ -d iris-360 ] || git clone https://github.com/speridlabs/iris-360.git
[ -d FlashVSR_Plus ] || git clone https://github.com/OpenImagingLab/FlashVSR_Plus.git
[ -d kandinsky-image-sr ] || git clone https://github.com/kandinskylab/kandinsky-image-sr.git
[ -d spatial-media ] || git clone https://github.com/google/spatial-media.git
git -C iris-360 checkout -q a0d02bb; git -C FlashVSR_Plus checkout -q b515ffc; git -C kandinsky-image-sr checkout -q f811922
env_flux3/bin/pip install av > logs/env_upgrade.txt 2>&1
(cd iris-360 && UV_PROJECT_ENVIRONMENT=/workspace/code/pano_xr/env_iris uv sync --no-dev --frozen --python 3.12) >> logs/env_upgrade.txt 2>&1
$CONDA create -y -p /workspace/code/pano_xr/env_flashvsr python=3.10 >> logs/env_upgrade.txt 2>&1
E=/workspace/code/pano_xr/env_flashvsr/bin
$E/pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126 >> logs/env_upgrade.txt 2>&1
$E/pip install -r FlashVSR_Plus/requirements.txt triton==3.3.0 setuptools==78.1.0 wheel >> logs/env_upgrade.txt 2>&1
$E/pip install --no-deps -e FlashVSR_Plus >> logs/env_upgrade.txt 2>&1
$E/pip install --no-build-isolation --no-deps -e FlashVSR_Plus/operators/flashvsr_attn >> logs/env_upgrade.txt 2>&1      # needs nvcc
$E/python -c "import torch,flashvsr_attn;print('torch',torch.__version__,torch.cuda.is_available())"
echo UPGRADE_ENV_DONE
