"""Paints a living thing into a 360 picture before a video is made from it. H3 starts and ends every clip on the picture, so an animal or a boat that is not in the picture has to come out of nothing and dissolve again; one that is in the picture stays whole.
  env_flux3/bin/python scripts/pano_add.py [--only forest_morning_p1] [--steps 40] [--tries 3] [--paste]
jobs/add.json: {name: {src, spots: [{yaw, pitch, w, h: place and size in degrees, what: 'a red deer with antlers stands ...'}, ...], seed}}. FLUX.2 klein base 9B edits a flat view (1024x1024) around each spot, only the painted thing goes back into the panorama.
Writes the picture back to `src`; the one before stays as out/before_add/<name>.png and is read again when the job is repeated."""
import argparse, json, time
import cv2, numpy as np, torch
from PIL import Image
from heal_seam import MC, ROOT
S = 1024


def flat(size, yaw, pitch, fov):
    """Panorama pixels of a flat view, and for every panorama pixel its place in the view (-1 = outside)."""
    W, H = size; f = S / 2 / np.tan(np.radians(fov) / 2); y, p = np.radians([yaw, pitch])
    R = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]]) @ np.array([[1, 0, 0], [0, np.cos(p), np.sin(p)], [0, -np.sin(p), np.cos(p)]])
    v, u = np.mgrid[0:S, 0:S].astype(np.float32); d = np.stack([(u + .5 - S / 2) / f, (S / 2 - v - .5) / f, np.ones_like(u)], -1) @ R.T; d /= np.linalg.norm(d, axis=-1, keepdims=True)
    there = ((np.arctan2(d[..., 0], d[..., 2]) / (2 * np.pi) + .5) * W - .5).astype(np.float32), ((.5 - np.arcsin(d[..., 1].clip(-1, 1)) / np.pi) * H - .5).astype(np.float32)
    v, u = np.mgrid[0:H, 0:W].astype(np.float32); lo, la = ((u + .5) / W - .5) * 2 * np.pi, (.5 - (v + .5) / H) * np.pi; d = np.stack([np.cos(la) * np.sin(lo), np.sin(la), np.cos(la) * np.cos(lo)], -1) @ R; z = np.where(d[..., 2] > .05, d[..., 2], np.nan)
    back = d[..., 0] / z * f + S / 2 - .5, S / 2 - .5 - d[..., 1] / z * f; return there, [np.where(np.isfinite(b), b, -9).astype(np.float32) for b in back]


def hug(old, new, rx, ry):
    """Fits light and colour of the edited view to the old one where nothing was painted; mask that hugs the painted thing with its shadow; share of the view's rim it runs over (it is cut there); its size."""
    v, u = np.mgrid[0:S, 0:S] - S / 2.; far = lambda k: (np.abs(u / rx) ** 4 + np.abs(v / ry) ** 4) ** .25 < k; small = lambda m, n: cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n)))
    for _ in range(2):
        d = np.abs(cv2.GaussianBlur(new - old, (0, 0), 3)).max(-1); calm = (d < max(6, np.percentile(d, 50))).astype(np.float32); w = cv2.GaussianBlur(calm, (0, 0), 60) + 1e-3
        new = new + cv2.GaussianBlur((old - new) * calm[..., None], (0, 0), 60) / w[..., None]
    d = cv2.GaussianBlur(np.abs(new - old).max(-1), (0, 0), 2.5); inner = max(np.abs(u).max() * .93 / rx, 1.9); allow = far(1.9) if inner <= 1.9 else far(2.6) & (np.abs(u) < S * .465) & (np.abs(v) < S * .465)
    n, lab, _, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx((d > 12).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))); seed = (d > 30) & far(.8)
    thing = np.isin(lab, [i for i in range(1, n) if (seed & (lab == i)).sum() > 150]); rim = allow & (cv2.erode(allow.astype(np.uint8), np.ones((5, 5), np.uint8)) == 0); m = small(thing & allow, 25)
    n, lab, st, _ = cv2.connectedComponentsWithStats(1 - m); m[np.isin(lab, [i for i in range(1, n) if st[i, 4] < 4000])] = 1
    return new, cv2.GaussianBlur(m.astype(np.float32), (0, 0), 5), float((thing & rim).sum() / rim.sum()), float(thing.mean())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--only', default=''); ap.add_argument('--steps', type=int, default=40); ap.add_argument('--guidance', type=float, default=4.0)
    ap.add_argument('--tries', type=int, default=3); ap.add_argument('--paste', action='store_true', help='only put the stored views back into the pictures again'); a = ap.parse_args()
    jobs = json.loads((ROOT / 'jobs/add.json').read_text()); only = set(filter(None, a.only.split(','))); keep = ROOT / 'out/before_add'; keep.mkdir(parents=True, exist_ok=True)
    if not a.paste:
        from diffusers import Flux2KleinPipeline
        pipe = Flux2KleinPipeline.from_pretrained(MC / 'FLUX.2-klein-base-9B', torch_dtype=torch.bfloat16).to('cuda'); pipe.set_progress_bar_config(disable=True)
    for name, j in jobs.items():
        if only and name not in only or not only and (keep / f'{name}.png').exists() != a.paste: continue
        t = time.time(); f = ROOT / j['src']; big = ROOT / 'out/pano8k' / f.name; f = big if big.exists() else f; k = keep / f'{name}.png'; said = []
        if not k.exists(): k.write_bytes(f.read_bytes())
        im = np.asarray(Image.open(k).convert('RGB')).copy()
        for i, s in enumerate(j['spots']):
            fov = float(np.clip(2.6 * max(s['w'], s['h']), 24, 80)); there, back = flat(im.shape[1::-1], s['yaw'], s['pitch'], fov); old = cv2.remap(im, *there, cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP)
            px = S / 2 / np.tan(np.radians(fov) / 2); rx, ry = [np.tan(np.radians(s[q]) / 2) * px * 1.25 for q in 'wh']; best = None
            for n in range(1 if a.paste else a.tries):                                       # another seed when the thing is cut by the rim of its place or drags a glow over the sky with it
                if a.paste: new = np.asarray(Image.open(keep / f'{name}_{i}.jpg'))[:, S:]
                else:
                    new = np.asarray(pipe(prompt=f"Add to this photo, exactly in the middle of the picture: {s['what']}. It is part of the scene: the same light, colours, haze and grain, soft contact shadow, right size for its distance. No second sun, no light rays, no glow around it. Everything else in the picture stays exactly as it is, the background keeps its brightness.",
                                          image=Image.fromarray(old), width=S, height=S, num_inference_steps=a.steps, guidance_scale=a.guidance, generator=torch.Generator('cuda').manual_seed(j.get('seed', 1) + i + 10 * n)).images[0])
                r = (new, *hug(old.astype(np.float32), new.astype(np.float32), rx, ry)); bad = r[3] + max(0, r[4] - .16) + (r[4] < .004)
                if best is None or bad < best[0]: best = bad, r
                if bad < .01: break
            new, full, m, cut, size = best[1]; said.append((n + 1, round(cut, 3), round(size, 3)))
            if not a.paste: Image.fromarray(np.hstack([old, new])).save(keep / f'{name}_{i}.jpg', quality=95)
            g = cv2.remap(m, *back, cv2.INTER_LINEAR, borderValue=0)[..., None]; full = cv2.remap(full.astype(np.float32), *back, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); im = (im * (1 - g) + full * g + .5).clip(0, 255).astype(np.uint8)
        Image.fromarray(im).save(f, compress_level=1); print('ADD', name, len(j['spots']), round(time.time() - t, 1), 'tries, cut, size', said, flush=True)


if __name__ == '__main__': main()
