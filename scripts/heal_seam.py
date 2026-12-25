"""Joins the two ends of a finished 360 photo: the photos of photo360_flux2.py have a visible vertical line straight behind the viewer.
  env_flux3/bin/python scripts/heal_seam.py [--only waterfall_p1,...] [--src out/drive_photos] [--out out/pano_joined] [--deg 16] [--steps 40] [--seed 1]
  env_flux3/bin/python scripts/heal_seam.py --pick jobs/photo360_r5_selection.json --out out/pano_iris        the chosen pictures of photo360_flux2.py, by scene name
FLUX.2 klein base 9B + the outpaint LoRA of photo360_flux2.py repaints a strip of 2 x --deg degrees around the line (wider towards the poles) at 4096x2048. Some pictures kept a trace of the line that way: jobs/heal_tries.json has the --deg and --seed that worked for them. The rest stays as it is, apart from a soft brightness correction of a few levels where the two ends differ (even) and the resampling of photos smaller than 4096x2048.
Writes OUT/<name>.png (the size of the photo) + <name>.json with the step over the ends before and after, in units of the picture's own column step."""
import argparse, json, time
from pathlib import Path
import numpy as np, torch
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
ROOT = Path('/workspace/code/pano_xr'); MC = ROOT / 'model-cache'; W, H, C = 4096, 2048, 1024      # C: columns shown to the model, the strip in their middle
PROMPT = 'Fill the green spaces according to the image. A seamless natural photograph. The scenery continues smoothly from the left side to the right side with the same light, colours, depth and texture; no line, no border, no split.'


def step(a):
    """Difference over the ends of the picture / the 99th percentile of the difference between neighbouring columns."""
    a = np.asarray(Image.fromarray(a).resize((1536, 768), Image.LANCZOS)).astype(np.float32); d = np.abs(np.diff(a, axis=1)).mean((0, 2))
    return round(float(np.abs(a[:, 0] - a[:, -1]).mean() / np.percentile(d, 99)), 2)


def even(a, n=96, r=128, reach=90):
    """A clear sky can be brighter at one end of the photo than at the other: both ends meet in the middle, the change fades out over `reach` degrees. Rows with texture at the ends stay as they are."""
    h, w = a.shape[:2]; s = np.asarray(Image.fromarray(a).resize((W, H), Image.LANCZOS)).astype(np.float32); ends = s[:, :n], s[:, -n:]; d = ends[1].mean(1) - ends[0].mean(1)
    calm = (1.5 - np.maximum(*(e.std(1).max(1) for e in ends)) / 8).clip(0, 1)[:, None]; k = np.hanning(2 * r + 1); k /= k.sum(); pad = lambda x, m: np.pad(x, ((r, r), (0, 0)), m)
    d = np.median(np.lib.stride_tricks.sliding_window_view(pad(d, 'reflect'), 2 * r + 1, 0), -1) * np.lib.stride_tricks.sliding_window_view(pad(calm, 'reflect'), 2 * r + 1, 0).min(-1).clip(0, 1) ** .5
    d = np.stack([np.convolve(pad(d, 'edge')[:, c], k, 'valid') for c in range(3)], 1); d = np.asarray([np.interp((np.arange(h) + .5) / h * H - .5, np.arange(H), d[:, c]) for c in range(3)], np.float32).T
    x = (np.arange(w) + .5) / w * 360; fade = lambda y: .5 * (np.cos(np.minimum(y / reach, 1) * np.pi) + 1); f = (.5 * fade(x) - .5 * fade(360 - x)).astype(np.float32)[None, :, None]
    if np.abs(d).max() < 1: return a
    return (a + d[:, None] * f + np.random.default_rng(0).random(a.shape, np.float32)).clip(0, 255).astype(np.uint8)                       # the noise keeps the slow change free of bands


def strip(deg):
    """1 where the picture is repainted: --deg to both sides of the line, wider towards the poles as the columns there are closer together."""
    lat = (np.arange(H) + .5) / H * np.pi - np.pi / 2; half = np.minimum(deg / np.cos(lat), 34)[:, None] / 360 * W
    return np.abs(np.arange(C) + .5 - C / 2)[None] - half                                          # distance to the border of the strip in columns, negative inside


def tone(new, old, d, gap=16, n=32, r=128):
    """The green leaves a cast in the strip: shift its colours so that they fit the old picture at both borders (n columns there, without the first `gap` ones, which are greener than the rest), linear in between.
    Along the border the running median over 2 r rows, so that a lamp or an animal there does not count."""
    new, old = new.astype(np.float32), old.astype(np.float32); left = np.arange(C) < C / 2; k = np.hanning(2 * r + 1); k /= k.sum(); s = []
    for side in (left, ~left):
        i, o = [((d >= a) & (d < b) & side)[..., None] for a, b in ((-gap - n, -gap), (0, n))]; x = (old * o).sum(1) / o.sum(1) - (new * i).sum(1) / i.sum(1)
        x = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(x, ((r, r), (0, 0)), 'reflect'), 2 * r + 1, 0), -1)
        s.append(np.stack([np.convolve(np.pad(x[:, c], r, 'edge'), k, 'valid') for c in range(3)], 1))
    half = (np.abs(np.arange(C) + .5 - C / 2)[None] - d)[:, :1]; w = ((np.arange(C) + .5 - C / 2)[None] / half / 2 + .5).clip(0, 1)[..., None]
    return (new + s[0][:, None] * (1 - w) + s[1][:, None] * w + .5).clip(0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--only', default=''); ap.add_argument('--pick', default='', help='{name: picture without .png}, instead of --src'); ap.add_argument('--src', default='out/drive_photos'); ap.add_argument('--out', default='out/pano_joined')
    ap.add_argument('--deg', type=float, default=0, help='0: jobs/heal_tries.json, else 16'); ap.add_argument('--steps', type=int, default=40); ap.add_argument('--guidance', type=float, default=4.0); ap.add_argument('--seed', type=int, default=0, help='0: jobs/heal_tries.json, else 1'); a = ap.parse_args()
    out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True); only = set(filter(None, a.only.split(',')))
    src = {n: ROOT / f'{f}.png' for n, f in json.loads((ROOT / a.pick).read_text()).items()} if a.pick else {f.stem: f for f in sorted((ROOT / a.src).glob('*.png'))}
    done = lambda f: f.exists() and 'after' in json.loads(f.read_text())                          # pano_image_iris.py writes NAME.json to out/pano_iris, too
    todo = [(n, f) for n, f in src.items() if (not only or n in only) and not done(out / f'{n}.json')]
    from diffusers import Flux2KleinInpaintPipeline
    pipe = Flux2KleinInpaintPipeline.from_pretrained(MC / 'FLUX.2-klein-base-9B', torch_dtype=torch.bfloat16)
    pipe.load_lora_weights(str(MC / 'flux-2-klein-9B-360-erp-outpaint-lora'), weight_name='flux-2-klein-9B-360-erp-outpaint-lora_V1.safetensors'); pipe.to('cuda'); pipe.set_progress_bar_config(disable=True)
    tries = json.loads((ROOT / 'jobs/heal_tries.json').read_text())
    for name, f in todo:
        deg, seed = tries.get(name, (16, 1)); deg, seed = a.deg or deg, a.seed or seed
        d = strip(deg); mask = Image.fromarray(((d < 0) * 255).astype(np.uint8)); soft = np.clip((-d - 16) / 24, 0, 1)[..., None]      # the join itself fades over 24 columns
        t = time.time(); im = Image.open(f).convert('RGB'); size = im.size; before = step(np.asarray(im)); im = Image.fromarray(even(np.asarray(im))); x0 = (W - C) // 2
        if im.width < W: im = im.resize((W, H), Image.LANCZOS)
        full = np.roll(np.asarray(im), im.width // 2, 1)
        old = np.asarray(Image.fromarray(full).resize((W, H), Image.LANCZOS))[:, x0:x0 + C]; small = old.copy(); small[d < 0] = (0, 255, 0)      # the model sees its input picture as well, with the old line in it the line comes back
        new = pipe(prompt=PROMPT, image=Image.fromarray(small), mask_image=mask, width=C, height=H, strength=1.0, num_inference_steps=a.steps, guidance_scale=a.guidance, generator=torch.Generator('cuda').manual_seed(seed)).images[0]
        new = Image.fromarray(tone(np.asarray(new.resize((C, H), Image.BICUBIC)), old, d)); k = im.width // W; big = lambda x, r=Image.BICUBIC: np.asarray(x.resize((C * k, H * k), r)).astype(np.float32); m = big(Image.fromarray((soft[..., 0] * 255).astype(np.uint8)))[..., None] / 255
        part = full[:, x0 * k:(x0 + C) * k]; full = full.copy(); full[:, x0 * k:(x0 + C) * k] = (part * (1 - m) + big(new) * m + .5).clip(0, 255).astype(np.uint8)
        full = np.roll(full, -(im.width // 2), 1); im = Image.fromarray(full); full = np.asarray(im.resize(size, Image.LANCZOS) if im.size != size else im); Image.fromarray(full).save(out / f'{name}.png', compress_level=1); info = dict(deg=deg, seed=seed, before=before, after=step(full), sec=round(time.time() - t, 1), vram_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1))
        (out / f'{name}.json').write_text(json.dumps(info)); print('HEAL', name, json.dumps(info), flush=True)
    print('DONE', len(todo), flush=True)


if __name__ == '__main__': main()
