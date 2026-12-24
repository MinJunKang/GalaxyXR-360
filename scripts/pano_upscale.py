"""Raw 360 loops of pano_video_h3.py (1536x768, 24 fps, sound) -> finished 7680x3840 mp4 (HEVC, equirectangular, stereo sound).
  0. the light of all frames is made equal, see even_light
  1. FlashVSR+ (turbo) on four upright strips of the ring, 1920 wide plus 128 columns of the neighbour on both sides; the shared columns cross-fade
  2. the clip runs with LEAD frames of its end in front, so the detail has settled at the first frame, and TAIL frames of its start behind, which cross-fade into the first ones: the loop stays closed
  3. sound at -20 LUFS, checked by CLAP; then the encoder of post_video.py (it works while the next clip is on the GPU)
  env_flashvsr/bin/python scripts/pano_upscale.py [--only NAME,NAME] [--shard 0/2] [--src out/pano_h3] [--out out/mp4/video]     40 GB VRAM"""
import argparse, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, torch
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


def even_light(x):
    """H3 shows many scenes brighter than their photo, so the light dips where the loop closes. The parts that stand still tell how: tone curves take every frame to the light of the middle.
    Light that really changes (aurora, clouds) is not touched. uint8 loop -> uint8 loop, largest correction in levels"""
    n = len(x); g = np.concatenate([F.avg_pool2d(torch.from_numpy(x[k:k + 32].copy()).cuda().permute(0, 3, 1, 2).float(), 4).cpu().numpy() for k in range(0, n, 32)]); m = np.sort(g[48:n - 48:3], 0); ref = m[len(m) // 2]
    still = (m[-3] - m[2]).max(0) < 3 + .05 * ref.mean(0); out = x.copy(); most = 0.
    if still.mean() < .05: return out, 0.
    g, ref = g[:, :, still], ref[:, still]; edges = np.r_[0, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160, 192, 224, 256]
    for k in range(n):
        for c in range(3):
            b = np.digitize(g[k, c], edges); p = np.array([(np.median(g[k, c][b == i]), np.median(ref[c][b == i])) for i in range(1, len(edges)) if (b == i).sum() > 200])
            u, r = np.r_[0, p[:, 0], 256], np.maximum.accumulate(np.r_[0, p[:, 1], 256 * max(1, p[-1, 1] / max(p[-1, 0], 1))]); lut = np.interp(np.arange(256), u, r); most = max(most, np.abs(p[:, 1] - p[:, 0]).max())
            out[k, ..., c] = lut.clip(0, 255).round().astype(np.uint8)[x[k, ..., c]]
    return out, float(most)


def finish(v, src, out, job, info, t0):
    wav = src.with_suffix('.level.wav'); a = np.frombuffer(subprocess.run(['ffmpeg', '-v', 'error', '-i', str(src.with_suffix('.wav')), '-f', 'f32le', '-'], capture_output=True, check=True).stdout, np.float32).reshape(-1, 2)
    info['lufs'] = save_level(a, wav); c = clap(wav, job['forbid'], job['sound']); g = v[:, ::8, ::8].astype(np.float32); step = np.abs(np.roll(g, -1, 0) - g).mean((1, 2, 3))
    info.update(clap={k: c[k] for k in ('top', 'worst', 'worst_p', 'ok', 'match')}, step=round(float(step.mean()), 2), loop_step=round(float(step[-1]), 2)); deliver(iter(v), len(v), out, 24, audio=wav, foa=False); wav.unlink()
    info.update(mb=round(out.stat().st_size / 1e6, 1), sec=round(time.time() - t0, 1)); out.with_suffix('.json').write_text(json.dumps(info, indent=1, ensure_ascii=False)); print('MP4', json.dumps(info), flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--jobs', default='jobs/pano_videos.json'); ap.add_argument('--src', default='out/pano_h3'); ap.add_argument('--out', default='out/mp4/video')
    ap.add_argument('--only', default='', help='comma separated job names'); ap.add_argument('--shard', default='0/1', help='i/n: every n-th job from i first, then the rest'); a = ap.parse_args()
    src, out = (ROOT / a.src).resolve(), (ROOT / a.out).resolve(); i, n = map(int, a.shard.split('/')); only = set(filter(None, a.only.split(',')))
    jobs = [j for j in json.loads((ROOT / a.jobs).read_text()) if not only or j['name'] in only]
    jobs = [j for k in range(n) for j in jobs[(i + k) % n::n] if (src / (j['name'] + '.json')).exists() and not (out / (j['name'] + '.json')).exists()]
    if not jobs: return print('DONE nothing to do', flush=True)
    pipe = load()
    with ThreadPoolExecutor(1) as pool:
        last = None
        for j in jobs:
            if not take(out, j['name']): continue
            t0 = time.time(); f = src / j['name']; h, w = 768, 1536
            x = np.frombuffer(subprocess.run(['ffmpeg', '-v', 'error', '-i', f'{f}.mkv', '-vf', f'scale={w}:{h}', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], capture_output=True, check=True).stdout, np.uint8).reshape(-1, h, w, 3)
            torch.cuda.reset_peak_memory_stats(); x, light = even_light(x); v = upscale(pipe, x); info = dict(name=j['name'], theme=j['theme'], frames=len(v), light=round(light, 1), sr_sec=round(time.time() - t0, 1), vram_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1)); print('SR', json.dumps(info), flush=True)
            if last: last.result()                                                       # at most one clip waits for the encoder: a clip takes 29 GB of memory
            last = pool.submit(finish, v, f, out / (j['name'] + '.mp4'), j, info, t0); del v
        if last: last.result()
    print('DONE', len(jobs), flush=True)


if __name__ == '__main__': main()
