"""The looping sound of a 360 photo with LTX-2.3: a small moving version of the scene is made together with its sound, and only the sound is kept.
Replaces HunyuanVideo-Foley (its license leaves out South Korea). No cross-fade: the sound is a ring like the clips of pano_video_ltx.py, --seconds long.
CLAP listens to every result; a sound with forbidden things in it, or far from the wished sound, is made again with another seed (at most --tries, the best one stays).
  env_flux3/bin/python scripts/sound_ltx.py [--only NAME,NAME] [--shard 0/2] [--seconds 60]
Input: jobs/pano_photos.json (or the moving clips, see resound.py) and the panorama of each scene. Output: out/pano_sound/NAME.wav (48 kHz stereo, -20 LUFS, peaks limited) and NAME.json."""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np, torch
from PIL import Image
ROOT = Path('/workspace/code/pano_xr'); sys.path.insert(0, str(ROOT / 'scripts'))
from pano_video_ltx import CELL, FPS, LATENTS, LORAS, MC, SIGMAS, SOUND, Pictures, Ring, encode_text, full_prompt, pano_of, ring_sound
Image.MAX_IMAGE_PIXELS = None
W, H = 768, 384                                      # the picture only guides the sound
MATCH = .3                                            # what the finished sounds of the first photos reach
good = lambda c: c['match'] - max(0, c['worst_p'] - .15)


def loudness(f):
    """Integrated loudness and true peak of a file."""
    r = subprocess.run(['ffmpeg', '-hide_banner', '-i', str(f), '-af', 'loudnorm=print_format=json', '-f', 'null', '-'], capture_output=True, text=True).stderr
    d = json.loads(r[r.rindex('{'):r.rindex('}') + 1]); return float(d['input_i']), float(d['input_tp'])


def limit(wav, top, r=240):
    """Turns single drops and cracks above `top` down within 5 ms, around the ring."""
    x = torch.from_numpy(wav).abs().amax(1)[None, None]; pad = lambda v: torch.cat([v[..., -2 * r:], v, v[..., :2 * r]], -1); n = 2 * r + 1; F = torch.nn.functional
    g = (top / F.max_pool1d(pad(x), n, 1, r).clamp(min=top)); return wav * F.avg_pool1d(g, n, 1, r)[0, 0, 2 * r:-2 * r, None].numpy()


def save_level(wav, f, lufs=-20., peak=-1.5):
    """One gain for the whole ring: a gain that changes over time would be heard at the loop point."""
    write = lambda x: subprocess.run(['ffmpeg', '-y', '-v', 'error', '-f', 'f32le', '-ar', '48000', '-ac', '2', '-i', '-', '-c:a', 'pcm_f32le', str(f)], input=x.astype(np.float32).tobytes(), check=True)
    write(wav); i, tp = loudness(f); g = min(lufs - i, peak - tp + 9); write(limit(wav * np.float32(10 ** (g / 20)), 10 ** (peak / 20))); return round(i, 1), round(loudness(f)[0], 1)


def clap(f, forbid, wish):
    r = subprocess.run([str(ROOT / 'env_foley/bin/python'), str(ROOT / 'scripts/clap_check.py'), str(f), forbid, wish], capture_output=True, text=True, check=True, env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''}).stdout
    return json.loads(r.strip().splitlines()[-1])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--jobs', default='jobs/pano_photos.json'); ap.add_argument('--out', default='out/pano_sound')
    ap.add_argument('--only', default='', help='comma separated job names'); ap.add_argument('--shard', default='0/1', help='i/n: every n-th job from i')
    ap.add_argument('--model', default='model-cache/LTX-2.3-Diffusers'); ap.add_argument('--seconds', type=int, default=60, help='a multiple of 12'); ap.add_argument('--tries', type=int, default=4)
    a = ap.parse_args()
    out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True); i, n = map(int, a.shard.split('/')); only = set(filter(None, a.only.split(','))); parts = a.seconds * FPS // (8 * LATENTS); L = parts * LATENTS
    pano = lambda j: pano_of(j) if 'photo' in j else ROOT / 'out/pano_iris' / f"{j['name']}.png"                    # the moving clips begin with a photo of another name
    jobs = [j for j in json.loads((ROOT / a.jobs).read_text()) if not only or j['name'] in only][i::n]
    jobs = [j for j in jobs if pano(j) and pano(j).exists() and not (out / (j['name'] + '.json')).exists()]
    if not jobs: return print('DONE nothing to do', flush=True)
    from diffusers import LTX2ConditionPipeline
    pipe = LTX2ConditionPipeline.from_pretrained(ROOT / a.model, torch_dtype=torch.bfloat16)
    pipe.load_lora_weights((MC / LORAS['distilled']).parent, weight_name=Path(LORAS['distilled']).name, adapter_name='distilled')
    pipe.fuse_lora(components=['transformer', 'connectors']); pipe.unload_lora_weights(); [getattr(pipe, k).to('cuda') for k in ('text_encoder', 'connectors')]; move = lambda x, d: tuple(y.to(d) for y in x)
    texts = {j['name']: move(encode_text(pipe, full_prompt(j['motion'], j['sound'])), 'cpu') for j in jobs}; pipe.text_encoder = pipe.connectors = None; torch.cuda.empty_cache()     # without them there is room for this beside H3
    pipe.to('cuda'); pipe.audio_vae.float(); pipe.vocoder.float()
    ring, pic = Ring(pipe.transformer), Pictures(pipe.vae)
    for j in jobs:
        t0 = time.time(); still = pic.encode(Image.open(pano(j)).convert('RGB'), W, H); text = move(texts[j['name']], 'cuda'); best = None; f = out / (j['name'] + '.wav')
        for k in range(a.tries):
            seed = j['seed'] + 1000 * k; rng = np.random.default_rng(seed); gen = torch.Generator('cuda').manual_seed(seed); noise = lambda *x: torch.randn(x, device='cuda', generator=gen)
            z, snd = noise(1, 128, L, H // CELL, W // CELL), noise(1, L * SOUND // 3, 128)
            for s, s2 in zip(SIGMAS, SIGMAS[1:]): z, snd = ring.step(text, z, snd, still, s, s2, rng, parts=parts, W=9 if s > .9 else 2, span=(0, 1), every=LATENTS)
            with torch.no_grad(): wav = ring_sound(pipe, snd)
            t = f.with_suffix('.try.wav'); level = save_level(wav, t); c = clap(t, j['forbid'], j['sound']); c['ok'] = c['ok'] and c['match'] >= MATCH; c['level'] = level; c['seed'] = seed
            if best is None or good(c) > good(best): best = c; t.rename(f)
            else: t.unlink()
            if c['ok']: break
        info = dict(name=j['name'], seconds=round(len(wav) / 48000, 2), **best, tries=k + 1, sec=round(time.time() - t0, 1), sound=j['sound'], forbid=j['forbid'])
        f.with_suffix('.json').write_text(json.dumps(info, indent=1, ensure_ascii=False)); print('SOUND', json.dumps(info), round(torch.cuda.max_memory_reserved() / 2**30, 1), 'GB', flush=True)
    print('DONE', len(jobs), flush=True)


if __name__ == '__main__': main()
