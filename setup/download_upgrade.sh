#!/usr/bin/env bash
# weights of the 12/24 models (300 GB). MiniMax-H3 and iris-360 need the accepted licence of the account in HF_TOKEN
set -e
cd /workspace/code/pano_xr
export HF_HUB_DISABLE_XET=1
python3 - <<'PY'
import subprocess
from huggingface_hub import snapshot_download
M = '/workspace/code/pano_xr/model-cache/'
for repo, d, want, skip in [
    ('speridlabs/iris-360', 'iris-360', ['Iris-360-dev/*', 'scheduler/*', 'text_encoder/*', 'tokenizer/*', 'vae/*', '*.md'], None),
    ('kandinskylab/Kandinsky-ImageSR-2.0', 'Kandinsky-ImageSR-2.0', None, ['assets/*']),
    ('diffusers/LTX-2.3-Diffusers', 'LTX-2.3-Diffusers', None, ['connectors/diffusion_pytorch_model.safetensors']),
    ('Lightricks/LTX-2.3', 'LTX-2.3', ['ltx-2.3-22b-distilled-lora-384-1.1.safetensors', 'ltx-2.3-spatial-upscaler-x2-1.1.safetensors', 'README.md'], None),      # the upscaler: only pano_video_ltx.py
    ('Lightricks/LTX-2-19b-LoRA-Camera-Control-Static', 'LTX-2-19b-LoRA-Camera-Control-Static', None, None),                 # only pano_video_ltx.py
    ('MiniMaxAI/MiniMax-H3', 'MiniMax-H3', ['transformer/*', 'text_encoder/*', 'vae/*', 'audio_vae/*', 'scheduler/*', 'audio_scheduler/*', 'processor/*', 'tokenizer/*', '*.json', 'LICENSE*', 'NOTICE*', 'README.md'], None),
    ('lightx2v/Minimax-h3-Turbo', 'Minimax-h3-Turbo', ['*fl2v_turbo_8step_v1.2_768p_bf16*', 'README*', 'LICENSE*'], None),
    ('ruchangyao/FlashVSR_plus', 'FlashVSR_plus', ['turbo/*', 'TCDecoder.ckpt', 'Wan2.1_VAE.pth', 'config.json', 'README.md'], None)]:
    snapshot_download(repo, local_dir=M + d, allow_patterns=want, ignore_patterns=skip, max_workers=4); print('OK', repo, flush=True)
    subprocess.run(['python3', 'scripts/verify_hf.py', repo, 'model-cache/' + d, *(want or ['*.safetensors'])])
PY
mkdir -p FlashVSR_Plus/ckpts
for f in turbo TCDecoder.ckpt Wan2.1_VAE.pth; do ln -sfn /workspace/code/pano_xr/model-cache/FlashVSR_plus/$f FlashVSR_Plus/ckpts/$f; done
echo UPGRADE_WEIGHTS_DONE
