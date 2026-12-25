"""Raw 360 loops of pano_video_h3.py (1536x768, 24 fps, sound) -> finished 7680x3840 mp4 (HEVC, equirectangular, stereo sound).
  0. what flies past close to the viewer is taken out, see take_flashes, the light of all frames is made equal, see even_light, a jump just before the end is dissolved, see soft_end, the photo's own look at the first frames is hidden, see hide_photo,
     and the rest around the loop point is shortened, see no_rest, so a clip gets 8.5 to 12.75 s long
  1. FlashVSR+ (turbo) on four upright strips of the ring, 1920 wide plus 128 columns of the neighbour on both sides; the shared columns cross-fade
  2. the clip runs with LEAD frames of its end in front, so the detail has settled at the first frame, and TAIL frames of its start behind, which cross-fade into the first ones: the loop stays closed
  3. the sound goes on over the loop point, see join_sound; -20 LUFS, checked by CLAP; then the encoder of post_video.py (it works while the next clip is on the GPU)
  env_flashvsr/bin/python scripts/pano_upscale.py [--only NAME,NAME] [--shard 0/2] [--src out/pano_h3] [--out out/mp4/video]     40 GB VRAM"""
import argparse, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2, numpy as np, torch
import torch.nn.functional as F
ROOT = Path('/workspace/code/pano_xr'); sys.path.insert(0, str(ROOT / 'scripts'))
from post_video import H8, W8, deliver
from sound_ltx import clap, save_level
from take_job import take
CODE = ROOT / 'FlashVSR_Plus'; LEAD, TAIL, SIDE, WRAP, PARTS = 17, 8, 128, 32, 4


class Tone:
    """Large soft colours from the input, detail from the output. Stands in for the wavelet filter of FlashVSR+, which took longer than the model."""
    def __init__(self, **k): pass

    def __call__(self, new, old):
        for k in range(new.shape[2]):
            y = new[:, :, k].cuda().float(); d = F.avg_pool2d(old[:, :, k].cuda().float() - y, 16); d = F.avg_pool2d(F.pad(d, (1, 1, 1, 1), mode='replicate'), 3, 1)
            new[:, :, k] = (y + F.interpolate(d, scale_factor=16, mode='bilinear', align_corners=False)).clamp(-1, 1).to(new.dtype)
        return new


def conv(self, x, cache=None):
    """The projection's 4x3x3 convolution as a 2D one over stacked frames: the same numbers, but bf16 conv3d is 25x slower."""
    p = list(self._causal_padding)
    if cache is not None: x = torch.cat([cache.to(x), x], 2); p[4] = max(0, p[4] - cache.shape[2])
    x = F.pad(x, p, mode='replicate')[0]; w = self.weight.transpose(1, 2).flatten(1, 2); n, s = self.kernel_size[0], self.stride[0]
    return torch.cat([F.conv2d(x[:, k:k + n].transpose(0, 1).flatten(0, 1)[None], w, self.bias) for k in range(0, x.shape[1] - n + 1, s)]).transpose(0, 1)[None]


def load():
    os.chdir(CODE); sys.path.insert(0, str(CODE))
    from inference import build_inference_pipeline
    from inference.presets import model_paths_for_mode, stream_config_for_mode
    from inference.runners import stream
    from models.conditioning import CausalConv3d
    CausalConv3d.forward = conv; stream.WaveletColorCorrector = Tone; stream._offload_dit = stream._restore_dit = lambda *a: None      # the card has room for the model and the decoder
    return build_inference_pipeline(stream_config_for_mode('turbo', decode_every=8, cache_offload_mode='never', color_correction=True), model_paths_for_mode(CODE, 'turbo'))


class Strip:
    """Takes the finished frames of one strip and puts them into the ring."""
    def __init__(self, full, i): self.full, self.i, self.k = full, i, 0; self.x0 = i * W8 // PARTS - SIDE; self.cols = np.arange(self.x0, self.x0 + W8 // PARTS + 2 * SIDE) % W8

    def append(self, v):
        v = ((v[0].cuda().permute(1, 2, 3, 0).float() + 1) * 127.5)[:len(self.full) - self.k]; e = 2 * SIDE; w = ((torch.arange(e, device=v.device) + .5) / e)[None, None, :, None]; f = self.full[self.k:self.k + len(v)]
        for s, c, old in ((slice(0, e), w, self.i > 0), (slice(-e, None), 1 - w, self.i == PARTS - 1)):         # neighbours that are already there
            if old: v[:, :, s] = v[:, :, s] * c + torch.from_numpy(f[:, :, self.cols[s]]).to(v.device) * (1 - c)
        v = v.round().byte().cpu().numpy(); a, b = self.cols[0], self.cols[-1] + 1
        if a < b: f[:, :, a:b] = v
        else: f[:, :, a:] = v[:, :, :W8 - a]; f[:, :, :b] = v[:, :, W8 - a:]
        self.k += len(v)


@torch.inference_mode()
def upscale(pipe, x):
    """uint8 loop [n, h, w, 3] -> uint8 [n, H8, W8, 3]"""
    from inference.preprocessing import TemporalVideoStream
    n, h, w = x.shape[:3]; order = np.arange(-LEAD, n + TAIL) % n; s = W8 // w; assert (w * s, h * s) == (W8, H8), (w, h); full = np.empty((len(order), H8, W8, 3), np.uint8)
    for part in range(PARTS):
        t = Strip(full, part); a = WRAP * s + t.x0; b = a + len(t.cols); assert a >= 0 and SIDE <= WRAP * s
        def chunks():
            for i in [order[:17], *(order[k:k + 16] for k in range(17, len(order), 16))]:
                y = torch.from_numpy(x[i]).cuda().permute(0, 3, 1, 2).float() / 127.5 - 1; y = torch.cat([y[..., -WRAP:], y, y[..., :WRAP]], -1)
                yield torch.stack([F.interpolate(f[None], scale_factor=s, mode='bicubic', align_corners=False)[0, :, :, a:b].clamp(-1, 1).half() for f in y], 1)[None]
        torch.manual_seed(1); pipe.runner.run(TemporalVideoStream(chunks(), 4), None, segment_writer=t, output_frame_limit=len(order)); assert t.k == len(order), t.k
    for k in range(TAIL):
        c = (k + 1) / (TAIL + 1); f = full[LEAD + k]; f[:] = (torch.from_numpy(f).cuda() * c + torch.from_numpy(full[LEAD + n + k]).cuda() * (1 - c)).round().byte().cpu().numpy()
    return full[LEAD:LEAD + n]


def take_flashes(x, K=8, most=.3):
    """H3 lets things fly past right in front of the viewer: a petal or a drop as a blurred disc of 10 to 30 degrees, there for one to eight frames; and parts of a field flash up. A large soft spot that differs from
    the frames before and after it, far more than that place moves by itself, gets the median of these frames. Small flakes and rain stay, and so does what sways: its median would be a blur.
    uint8 loop -> uint8 loop, [frames repaired, largest share of a picture]"""
    n, H, W = x.shape[:3]; dev = 'cuda' if torch.cuda.is_available() else 'cpu'; ring = lambda y, r: F.pad(F.pad(y, (r, r, 0, 0), mode='circular'), (0, 0, r, r), mode='replicate'); grow = lambda y, r: F.max_pool2d(ring(y, r), 2 * r + 1, 1)
    k = torch.exp(-.5 * (torch.arange(-6, 7, device=dev) / 2.) ** 2); k = k / k.sum(); soft = lambda y: F.conv2d(F.conv2d(ring(y, 6), k.view(1, 1, 1, -1)), k.view(1, 1, -1, 1)); win = lambda t: [(t + q) % n for q in range(-K, K + 1)]
    fine = lambda y: soft(F.avg_pool2d((y - soft(y)).abs(), 2)); s, g, e = [], [], []                       # large parts in colour, a grey picture of half the size, how much detail it has where
    for t in range(0, n, 16):
        y = torch.from_numpy(x[t:t + 16].copy()).to(dev).permute(0, 3, 1, 2).float(); s.append(soft(F.avg_pool2d(y, 4).flatten(0, 1)[:, None]).view(-1, 3, H // 4, W // 4)); g.append(F.avg_pool2d(y.mean(1, keepdim=True), 2)); e.append(fine(g[-1]))
    s, g, e = torch.cat(s), torch.cat(g), torch.cat(e); out = x.copy(); done, share = 0, 0.
    for t in range(n):
        v = s[win(t)]; m = v.median(0).values; usual = (v - m).abs().median(0).values.amax(0); r = (s[t] - m).abs().amax(0)
        new = torch.maximum(s[t] - grow(m[None], 3)[0], -s[t] - grow(-m[None], 3)[0]).amax(0)                          # not to be found close by, as it is when something sways or drifts
        seed = ((new > 8) & (r > (4 * usual).clamp(min=10))).float()[None, None]
        if not seed.any(): continue
        sharp = fine(g[win(t)].median(0).values[None]) > .7 * e[win(t)].median(0).values[None] - .3; may = (r > (2 * usual).clamp(min=4)).float()[None, None] * sharp; seed = seed * sharp
        for _ in range(12): seed = grow(seed, 2) * may
        a = seed.mean().item()
        if a < 2e-4 or a > most: continue                                                # nothing, or the light of the whole scene
        w = F.interpolate(soft(grow(seed, 4)), size=(H, W), mode='bilinear')[0, 0]; y, c = torch.nonzero(w > .004, as_tuple=True); w = w[y, c][:, None]; y, c = y.cpu().numpy(), c.cpu().numpy()
        med = torch.stack([torch.from_numpy(x[q][y, c]).to(dev) for q in win(t)]).median(0).values.float(); out[t][y, c] = (torch.from_numpy(x[t][y, c]).to(dev).float() * (1 - w) + med * w).round().byte().cpu().numpy(); done += 1; share = max(share, a)
    return out, [done, round(share, 3)]


def even_light(x):
    """H3 shows many scenes brighter than their photo, so the light dips where the loop closes. The parts that stand still tell how: tone curves take every frame to the light of the middle.
    Light that really changes (aurora, clouds) is not touched. uint8 loop -> uint8 loop, largest correction in levels"""
    n = len(x); dev = 'cuda' if torch.cuda.is_available() else 'cpu'; g = np.concatenate([F.avg_pool2d(torch.from_numpy(x[k:k + 32].copy()).to(dev).permute(0, 3, 1, 2).float(), 4).cpu().numpy() for k in range(0, n, 32)]); m = np.sort(g[48:n - 48:3], 0); ref = m[len(m) // 2]
    still = (m[-3] - m[2]).max(0) < 3 + .05 * ref.mean(0)
    if still.mean() < .05: return x.copy(), 0.
    g, ref = g[:, :, still], ref[:, still]; edges = np.r_[0, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160, 192, 224, 256]; tone = np.zeros((n, 3, 256))
    for k in range(n):
        d = ref - g[k]; near = (np.abs(d - np.median(d, 1, keepdims=True)) < 30).all(0)     # without what passes in front, as a falling leaf
        for c in range(3):
            b = np.digitize(g[k, c], edges); p = np.array([(np.median(g[k, c][q]), np.median(ref[c][q])) for i in range(1, len(edges)) if (q := (b == i) & near).sum() > max(200, .5 * (b == i).sum())]).reshape(-1, 2)
            if len(p): tone[k, c] = np.interp(np.arange(256), p[:, 0], p[:, 1] - p[:, 0])
    tone = np.median([np.roll(tone, r, 0) for r in range(-2, 3)], 0); out = np.empty_like(x)
    for k in range(n):
        for c in range(3): out[k, ..., c] = np.maximum.accumulate((np.arange(256) + tone[k, c]).clip(0, 255)).round().astype(np.uint8)[x[k, ..., c]]
    return out, float(np.abs(tone).max())


def soft_end(x, last=4, over=20):
    """Some clips jump to the photo one or two frames before the end, often only in the sky. Where they do, the frames before it dissolve into the first one after it. uint8 loop -> uint8 loop, [largest jump, share of the picture]"""
    g = x[-last - 13:].astype(np.float32); n, H, W = g.shape[:3]; g = g.reshape(n, H // 16, 16, W // 16, 16, 3).mean((2, 4)); d = np.abs(np.diff(g, axis=0)).mean(-1)
    d = sum(np.roll(np.pad(d, ((0, 0), (1, 1), (0, 0)), 'edge'), k, 2)[:, 1 + j:H // 16 + 1 + j] for k in (-1, 0, 1) for j in (-1, 0, 1)) / 9
    t = 12 + int(d[12:].mean((1, 2)).argmax()); m = np.clip((d[t] - 2 * np.median(d[t - 12:t], 0) - 1) / 2, 0, 1); share = round(float((m > .5).mean()), 3)
    if share < .003: return x, None
    m = cv2.dilate(m, np.ones((3, 3))); m = cv2.resize(np.pad(m, ((0, 0), (4, 4)), 'wrap'), (W + 128, H), interpolation=cv2.INTER_LINEAR); m = cv2.GaussianBlur(m, (0, 0), 12)[:, 64:-64, None]; t += len(x) - n; out = x.copy()
    for k in range(over): c = m * (.5 - .5 * np.cos(np.pi * (k + 1) / (over + 1))); f = t - over + 1 + k; out[f] = (x[f] * (1 - c) + x[t + 1] * c).round().astype(np.uint8)
    return out, [round(float(d[t - len(x) + n].max()), 1), share]


def hide_photo(x, first=9, near=16):
    """The first frames are the photo itself, and what H3 makes of it has slightly other tones and contrast: at every loop the picture jumped for a third of a second. Parts that stand still
    around the loop point get these frames from both sides of it; moving parts keep theirs, with the local light and contrast of both sides. uint8 loop -> uint8 loop, [mean, largest change of light, still share]"""
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'; pic = lambda k: torch.from_numpy(x[k % len(x)].copy()).to(dev).permute(2, 0, 1)[None].float()
    ring = lambda y, r: F.pad(F.pad(y, (r, r, 0, 0), mode='circular'), (0, 0, r, r), mode='replicate'); box = lambda y, r: F.avg_pool2d(F.avg_pool2d(ring(y, r), (2 * r + 1, 1), 1), (1, 2 * r + 1), 1); soft = lambda y, r: box(box(y, r), r)
    stats = lambda y: ((m := soft(y, 12)), (soft(y * y, 12) - m * m).clamp(min=0).sqrt() + 1); same = lambda v: (v.amax(0) - v.amin(0)).amax(0) < 6; parts = lambda v: soft(1 - F.max_pool2d(ring((~v).float()[None, None], 6), 13, 1), 4)
    sides = [[pic(k) for k in s] for s in (range(-near - 1, -1, 3), range(first + 1, first + near + 1, 3))]; still = parts(same(torch.cat([soft(y, 2) for s in sides for y in s])))
    q = [[torch.cat(z) for z in zip(*map(stats, s))] for s in sides]; calm = parts(same(q[0][0]) & same(q[1][0])) + 1e-6; (ma, sa), (mb, sb) = [[z.mean(0, keepdim=True) for z in s] for s in q]
    a, b = pic(-2), pic(first + 1); out = x.copy(); change, new, odd = [], [], torch.zeros_like(still); far_off = lambda y, z: soft((y - z).abs().mean(1, keepdim=True), 6)
    for k in range(first):
        y = pic(k); c = (k + 2) / (first + 3); m, s = stats(y); d = ma * (1 - c) + mb * c - m; far = soft(d * calm, 96) / soft(calm, 96) * (soft(calm, 96) / .05).clamp(max=1); change.append(d * calm + far * (1 - calm))
        y = y + change[-1] + calm * (y - m) * ((sa * (1 - c) + sb * c) / s - 1).clamp(-.5, 1); t = a * (1 - c) + b * c; new.append((y, t))
        odd = torch.maximum(odd, ((far_off(y, t) - 2 * far_off(a, b) - 4) / 4).clamp(0, 1))                       # nothing like the frames on both sides: a broken spot of H3
    still = torch.maximum(still, soft(F.max_pool2d(ring(odd, 12), 25, 1), 4)) if odd.mean() < .02 else torch.ones_like(still)      # broken all over, as a cloud of coloured shards: none of it stays
    for k, (y, t) in enumerate(new): out[k] = (y * (1 - still) + t * still)[0].round().clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()
    d = torch.cat(change).abs(); return out, [round(d.mean().item(), 1), round(d.max().item(), 1), round(still.mean().item(), 2)]


def no_rest(x, reach=102, least=204):
    """H3 begins and ends in the photo and comes to rest there, for half a second up to four: at every loop the scene stood still for a while. The frames on both sides of the loop point are walked in larger
    steps, none of which carries anything further, or changes the picture more, than the usual steps of this clip. uint8 loop -> the frames that stay, at least 8.5 s"""
    n, W, H = len(x), 1024, 512; lat = lambda k: np.cos((np.arange(k) + .5) / k * np.pi - np.pi / 2) / k * np.pi / 2; area = np.repeat(lat(32) / 64, 64)
    with ThreadPoolExecutor(16) as pool:
        g = list(pool.map(lambda y: cv2.cvtColor(cv2.resize(y, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY), x)); s = [cv2.resize(y, (256, 128), interpolation=cv2.INTER_AREA).astype(np.float32) for y in g]
        v = np.stack(list(pool.map(lambda k: cv2.resize(np.linalg.norm(cv2.calcOpticalFlowFarneback(g[(k - 2) % n], g[(k + 2) % n], None, .5, 4, 21, 3, 5, 1.1, 0), axis=-1), (64, 32), interpolation=cv2.INTER_AREA).ravel() / 4, range(n))))      # pixels a frame in 32x64 fields
    o = np.argsort(-v.mean(0)); busy = o[np.cumsum(area[o]) < .2]; mean = lambda m: (m[busy] * area[busy]).sum() / area[busy].sum()                                  # the fifth of the sphere where most happens
    fast = lambda m, share=.02: (o := np.argsort(-m), m[o][np.searchsorted(np.cumsum(area[o]), share)])[1]; change = lambda a, b: np.abs(s[a % n] - s[b % n]).mean(1) @ lat(128)      # the fastest fiftieth; the difference of two frames
    um, uf, us = (np.median([f(v[k]) for k in range(reach, n - reach)]) for f in (mean, fast, lambda m: fast(m, .002)))      # the last one for a plume of smoke, a bird
    uc = np.percentile([change(k, k + 1) for k in range(reach, n - reach)], 95)             # resting frames flicker too: with the median hardly any of them went
    while True:
        t, path = -reach, []
        while t < reach:
            path.append(t % n); k, m = 1, v[t % n] + v[(t + 1) % n]
            while t + k < reach and mean(m) < .6 * um and fast(m) < .8 * uf and fast(m, .002) < us and change(t, t + k + 1) < uc: k += 1; m = m + v[(t + k) % n]
            t += k
        keep = np.array(sorted({*path, *range(reach, n - reach)}))
        if len(keep) >= least: return keep
        reach -= 6


def join_sound(a, keep, n, sr=48000, fps=24):
    """The sound for the frames that stay: where frames are left out, the sound from before fades into the sound after them, for a second. H3 also begins many sounds from near silence; where the loop point
    is quieter than the rest, an even part of the same sound fills it up. [samples, 2] -> [samples, 2], how far the quietest quarter of a second at the loop point is below the usual level, before and after, in dB"""
    f, q = sr // fps, sr // 20; gap = np.diff(np.r_[keep, keep[0] + n]); rel = (keep + n // 2) % n - n // 2
    if (gap > 1).any():
        lo, hi = rel[gap > 1].min(), (rel + gap)[gap > 1].max()
        while ((rel >= lo) & (rel < hi)).sum() < fps: lo, hi = lo - 1, hi + 1
        m = ((rel >= lo) & (rel < hi)).sum() * f; at = lambda k, l: np.take(a, np.arange(k, k + l), 0, mode='wrap'); c = np.clip((np.arange(m) + .5 - (m - sr) / 2) / sr, 0, 1)[:, None] * np.pi / 2
        a = np.roll(np.concatenate([at(hi * f, (n - hi + lo) * f), at(lo * f, m) * np.cos(c) + at(hi * f - m, m) * np.sin(c)]), np.searchsorted(keep, hi % n) * f, 0)
    L = len(a) // q; mid = (np.arange(L) + L // 2) % L - L // 2
    def loud(a): e = (a[:len(a) // q * q].reshape(-1, 2 * q) ** 2).mean(1); return np.sqrt(sum(np.roll(e, k) for k in range(-2, 3)) / 5) + 1e-6      # quarters of a second, 20 a second
    e = loud(a); usual = np.median(e[np.abs(mid) > 60]); low = lambda e, l=-15, r=15: round(float(20 * np.log10(e[(mid >= l) & (mid <= r)].min() / usual)), 1); was = low(e)
    if was > -4: return a.astype(np.float32), [was, was]
    l, r = (next((s * k for k in range(15, 70) if e[np.arange(k, k + 5) * s % L].min() > .7 * usual), s * 70) for s in (-1, 1))                 # the hole: until the sound is there again
    k = min(range(L), key=lambda k: (z := e[np.arange(k, k + 90) % L], np.log(z).std() + abs(np.log(np.median(z) / usual)))[1])                # the most even 4.5 s, as a ring of 4 s
    p = np.take(a, np.arange(k * q, (k + 90) * q), 0, mode='wrap'); c = (np.arange(10 * q) + .5)[:, None] / (10 * q) * np.pi / 2; p = np.concatenate([p[:10 * q] * np.sin(c) + p[80 * q:] * np.cos(c), p[10 * q:80 * q]])
    u = np.arange(l - 10, r + 11); need = np.sqrt((.85 * usual) ** 2 - np.minimum(e[u % L], .85 * usual) ** 2) * np.clip((u - l + 10) / 10, 0, 1) * np.clip((r + 10 - u) / 10, 0, 1) / loud(p)[u % 80]
    t = np.arange(u[0] * q, (u[-1] + 1) * q); a = a.copy(); a[t] += p[t % len(p)] * np.interp(t / q - .5, u, need)[:, None].astype(np.float32); return a.astype(np.float32), [was, low(loud(a), l - 10, r + 10)]


def finish(v, keep, n, src, out, job, info, t0):
    wav = src.with_suffix('.level.wav'); a = np.frombuffer(subprocess.run(['ffmpeg', '-v', 'error', '-i', str(src.with_suffix('.wav')), '-f', 'f32le', '-'], capture_output=True, check=True).stdout, np.float32).reshape(-1, 2); a, info['join'] = join_sound(a, keep, n)
    info['lufs'] = save_level(a, wav); c = clap(wav, job['forbid'], job['sound']); g = v[:, ::8, ::8].astype(np.float32); step = np.abs(np.roll(g, -1, 0) - g).mean((1, 2, 3))
    info.update(clap={k: c[k] for k in ('top', 'worst', 'worst_p', 'ok', 'match')}, step=round(float(step.mean()), 2), loop_step=round(float(step[-1]), 2)); deliver(iter(v), len(v), out, 24, audio=wav, foa=False); wav.unlink()
    info.update(mb=round(out.stat().st_size / 1e6, 1), sec=round(time.time() - t0, 1)); out.with_suffix('.json').write_text(json.dumps(info, indent=1, ensure_ascii=False)); print('MP4', json.dumps(info), flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--jobs', default='jobs/pano_videos.json'); ap.add_argument('--src', default='out/pano_h3'); ap.add_argument('--out', default='out/mp4/video')
    ap.add_argument('--only', default='', help='comma separated job names'); ap.add_argument('--shard', default='0/1', help='i/n: every n-th job from i first, then the rest'); a = ap.parse_args()
    src, out = (ROOT / a.src).resolve(), (ROOT / a.out).resolve(); i, n = map(int, a.shard.split('/')); only = set(filter(None, a.only.split(',')))
    jobs = [j for j in json.loads((ROOT / a.jobs).read_text()) if not only or j['name'] in only]
    jobs = [j for k in range(n) for j in jobs[(i + k) % n::n] if (f := src / (j['name'] + '.json')).exists() and json.loads(f.read_text()).get('ok', True) and not (out / f.name).exists()]     # "ok" is false: the clip left its scene, to be looked at
    if not jobs: return print('DONE nothing to do', flush=True)
    pipe = load()
    with ThreadPoolExecutor(1) as pool:
        last = None
        for j in jobs:
            if not take(out, j['name']): continue
            t0 = time.time(); f = src / j['name']; h, w = 768, 1536
            x = np.frombuffer(subprocess.run(['ffmpeg', '-v', 'error', '-i', f'{f}.mkv', '-vf', f'scale={w}:{h}', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], capture_output=True, check=True).stdout, np.uint8).reshape(-1, h, w, 3)
            torch.cuda.reset_peak_memory_stats(); x, flash = take_flashes(x); x, light = even_light(x); x, jump = soft_end(x); x, photo = hide_photo(x); keep = no_rest(x); v = upscale(pipe, x[keep]); info = dict(name=j['name'], theme=j['theme'], frames=len(v), rest=len(x) - len(v), flash=flash, light=round(light, 1), jump=jump, photo=photo, sr_sec=round(time.time() - t0, 1), vram_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1)); print('SR', json.dumps(info), flush=True)
            if last: last.result()                                                       # at most one clip waits for the encoder: a clip takes 29 GB of memory
            last = pool.submit(finish, v, keep, len(x), f, out / (j['name'] + '.mp4'), j, info, t0); del v
        if last: last.result()
    print('DONE', len(jobs), flush=True)


if __name__ == '__main__': main()
