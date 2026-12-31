"""Repairs a small fault in a raw film (out/pano_h3/<name>.mkv, 1536x768) instead of making the whole film again. Run it before pano_upscale.py.
  env_flux3/bin/python scripts/repair_clip.py KIND NAME ARGS...          one repair
  env_flux3/bin/python scripts/repair_clip.py recorded NAME ...          the repairs of the published film, in order: jobs/film_takes.json
  env_flux3/bin/python scripts/repair_clip.py jumps NAME ...             the three largest jumps of each film (frame, change to the next frame, how many times the usual change)
  env_flux3/bin/python scripts/repair_clip.py picture FILE.png ...       takes the tone step (seam, below) out of pictures healed by heal_seam.py --deg 24, before filming. Once per picture
Boxes X0 Y0 X1 Y1 are shares of the picture (0..1, from the upper left).
  median   X0 Y0 X1 Y1 [R=6]                   things that show up for one or a few frames (shadows, spots) go away: median of R frames before and after
  freeze   SIGMA X0 Y0 X1 Y1 [X0 Y0 X1 Y1 ...]  things that jump every frame stand still: the first frame, lit by the slow light of the film (light over SIGMA pixels)
  soften   X0 Y0 X1 Y1 T0 T1 SIGMA             flashes glow up and fade: mean over SIGMA frames between the frames T0 and T1; what stands still stays sharp
  unstrobe X0 Y0 X1 Y1 [SIGMA=10]              a lit front that flashes many times a second changes slowly: only its jumping pixels are averaged over SIGMA frames
  despeck  orange|any THRESHOLD [X0 Y0 X1 Y1] [R=6]   blurred specks that fly past are replaced by the median of R frames before and after; what stays longer is left alone
  spots    YAW,PITCH,DEG ...                   small things that stand still in an even sky are painted over with the sky around them, frame by frame
  swell    X0 Y0 X1 Y1 [AMP=12] [WAVES=3] [SHORE0 SHORE1] [LIGHT=.22]   water whose waves jump is made anew from the first frame: WAVES slow swells of AMP pixels per loop,
           fine ripples, breathing light. The sway ends between the heights SHORE0 and SHORE1, bright points below twinkle. X0 < 0 goes round the back
  melt     CUT K [still]                       the film jumps after frame CUT: the K frames before melt into the frames after it played backwards (still: without following the motion)
  gap      A B                                 the frames between A and B, also over the loop point, are drawn again as a morph from A to B
  tone     CUT K                               only light and tint jump after frame CUT: the smooth part of the jump comes in little by little over the K frames before
  end      LAST K                              the film jumps after frame LAST, just before the loop point: the last K frames fade into the first frame with its clouds moved back
  seam     [still]                             a faint tone step on both sides of the healed strip behind the viewer goes away, measured 17 times in the loop (still: once)
The film before the repair is kept in out/old_h3/<kind>/."""
import json, os, subprocess, sys
from pathlib import Path
import cv2, numpy as np
ROOT = Path('/workspace/code/pano_xr'); FILMS = ROOT / 'out/pano_h3'


def load(f):
    v = cv2.VideoCapture(str(f)); a = []
    while (x := v.read())[0]: a.append(x[1])
    return np.stack(a)


def save(f, a):
    subprocess.run(['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{a.shape[2]}x{a.shape[1]}', '-r', '24', '-i', '-', '-c:v', 'ffv1', '-level', '3', '-g', '1', '-slices', '16', '-pix_fmt', 'bgr0', str(f)], input=a.tobytes(), check=True)


def cut(a, x0, y0, x1, y1): H, W = a.shape[1:3]; return np.s_[:, int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W)]


def mask(b, rim=14, blur=5, open_=(0, 0, 0, 0)):
    """1 inside the box, soft towards its edges; open_: sides that lie on the edge of the picture stay whole."""
    m = np.zeros(b.shape[1:3], np.float32); l, t, r, d = (0 if o else rim for o in open_); m[t:m.shape[0] - d, l:m.shape[1] - r] = 1; return cv2.GaussianBlur(m, (0, 0), blur)[..., None]


def bell(sg, r): k = np.exp(-.5 * (np.arange(-r, r + 1) / sg) ** 2); return k / k.sum()


def u8(x): return x.round().clip(0, 255)


def median(a, x0, y0, x1, y1, R=6):
    s = cut(a, x0, y0, x1, y1); b = a[s]; m = mask(b); R = int(R); a[s] = u8(b * (1 - m) + np.stack([np.median(b[max(0, t - R):t + R + 1], 0) for t in range(len(b))]) * m); return a


def freeze(a, sg, *q):
    T = np.arange(len(a)); k = bell(3, 9)
    for x0, y0, x1, y1 in zip(*[iter(q)] * 4):
        s = cut(a, x0, y0, x1, y1); b = a[s].astype(np.float32); lo = np.stack([cv2.GaussianBlur(x, (0, 0), sg) for x in b]) + 4; lo = sum(k[j + 9] * lo[(T + j).clip(0, len(a) - 1)] for j in range(-9, 10))
        m = mask(b, open_=(x0 <= 0, y0 <= 0, x1 >= 1, y1 >= 1)); a[s] = u8(b * (1 - m) + b[0] * np.clip(lo / lo[0], .3, 3) * m)
    return a


def soften(a, x0, y0, x1, y1, t0, t1, sg):
    s = cut(a, x0, y0, x1, y1); b = a[s].astype(np.float32); r = int(3 * sg); k = bell(sg, r); m = mask(b, 10, 4); c = a[s]
    for t in range(int(t0), int(t1)): w = min(1, (t - t0 + 1) / 8, (t1 - t) / 8) * m; c[t] = u8(b[t] * (1 - w) + sum(k[q + r] * b[min(max(t + q, 0), len(b) - 1)] for q in range(-r, r + 1)) * w)
    return a


def unstrobe(a, x0, y0, x1, y1, sg=10):
    s = cut(a, x0, y0, x1, y1); b = a[s].astype(np.float32); T = len(a); jump = np.sort(np.abs(np.diff(b.mean(3), axis=0)), 0)[-T // 8]
    m = cv2.morphologyEx(cv2.morphologyEx((jump > 14).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3))), cv2.MORPH_CLOSE, np.ones((15, 15))); _, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if len(st) < 2: sys.exit('nothing in this box flashes')
    m = cv2.dilate((lab == 1 + int(st[1:, 4].argmax())).astype(np.uint8), np.ones((5, 5))); edge = np.zeros_like(m); edge[4:-4, 4:-4] = 1; m = cv2.GaussianBlur((m * edge).astype(np.float32), (0, 0), 2)[None, ..., None]
    r = int(3 * sg); a[s] = u8(b * (1 - m) + sum(w * b[(np.arange(T) + d) % T] for d, w in zip(range(-r, r + 1), bell(sg, r))) * m); return a


def despeck(a, how, thr, *q):
    import torch
    x0, y0, x1, y1 = q[:4] or (0, 0, 1, 1); r = int(q[4]) if len(q) > 4 else 6; a = torch.from_numpy(a); T, H, W, _ = a.shape; zone = np.zeros((H, W), np.float32); zone[int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W)] = 1; out = a.clone()
    for t in range(T):
        m = a[[(t + i) % T for i in range(-r, r + 1)]].float().median(0).values; x = a[t].float(); d = x - m; k = ((d[..., 2] - d[..., 0] if how == 'orange' else d.abs().mean(-1)) > thr).numpy() * zone
        k = cv2.dilate(cv2.morphologyEx(k.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2))), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))); w = torch.from_numpy(cv2.GaussianBlur(k.astype(np.float32), (0, 0), 2.5))[..., None]
        out[t] = (x * (1 - w) + m * w).round().clamp(0, 255).byte()
    return out.numpy()


def spots(a, *places):
    H, W = a.shape[1:3]
    for s in places:
        yaw, pit, deg = map(float, s.split(',')); k = 1 / np.cos(np.radians(pit)); cx, cy = (yaw / 360 + .5) * W, (.5 - pit / 180) * H; r = deg / 360 * H; R = int(5 * r * k); xs = np.arange(int(cx) - R, int(cx) + R + 1) % W; y0, y1 = int(cy - 4 * r), int(cy + 4 * r) + 1
        p = a[:, y0:y1][:, :, xs].astype(np.float32); yy, xx = np.mgrid[y0:y1, :len(xs)]; d = np.hypot((xx - R) / k, yy - cy) / r; ring = (d > 1.1) & (d < 3); w = np.clip((1.25 - d) / .3, 0, 1).astype(np.float32)[..., None]
        A = lambda m: np.stack([np.ones(m.sum()), xx[m] - R, yy[m] - cy, (xx[m] - R) ** 2, (yy[m] - cy) ** 2, (xx[m] - R) * (yy[m] - cy)], 1).astype(np.float32)
        c = np.linalg.lstsq(A(ring), p[:, ring].transpose(1, 0, 2).reshape(ring.sum(), -1), rcond=None)[0]; fill = (A(np.ones_like(ring)) @ c).reshape(*d.shape, len(a), 3).transpose(2, 0, 1, 3)      # a smooth sky fitted to the ring around the thing
        a[:, y0:y1, xs] = u8(p * (1 - w) + (fill + np.roll(np.where(ring[None, ..., None], p - fill, 0), int(2 * r), 1)) * w)                                                                            # with the grain of the ring
    return a


def swell(a, x0, y0, x1, y1, A=12, K=3, S0=None, S1=None, LI=.22):
    if S0 is None: S0, S1 = y1, y1 + .01
    T, H, W = a.shape[:3]; sh = int(round(x0 * W)); a = np.roll(a, -sh, 2); w, r0, r1 = int(round((x1 - x0) * W)), int(y0 * H), int(y1 * H); base = a[0].astype(np.float32); Y, X = np.mgrid[0:H, 0:W].astype(np.float32); tau = 2 * np.pi
    ramp = lambda q, k: np.clip(q / k, 0, 1) ** 2 * (3 - 2 * np.clip(q / k, 0, 1)); m = ramp(X - 2, 50) * ramp(w - 2 - X, 50) * ramp(Y - r0, 14) * ramp(r1 - Y, 40); q = m[..., None]
    d = np.clip((Y - r0) / (r1 - r0), 0, 1); sea = 1 - ramp(Y - S0 * H, max(1, (S1 - S0) * H)); far = (np.sqrt(d) + .15) * sea; ph = X / W * tau * 2                        # ph: the swells arrive a little later further along the shore
    rnd = cv2.GaussianBlur(np.random.default_rng(1).normal(size=(H, W)).astype(np.float32), (0, 0), 5); rnd = rnd / rnd.std() * 2.5; top = base.max(2); lit = np.clip((top - cv2.GaussianBlur(top, (0, 0), 8) - 25) / 60, 0, 1) * (1 - sea)
    slow = lambda x: cv2.GaussianBlur(cv2.resize(x.astype(np.float32), (W // 8, H // 8), interpolation=cv2.INTER_AREA), (0, 0), 9) + 6; b0 = slow(base); u = tau * Y / (14 + 30 * d); c = np.sin(X / 37) * 1.5; z = tau * X / 90 + tau * Y / 41
    for t in range(T):
        p = tau * t / 255                                                                                                                                                         # 306 frames: the last 51 fade into the first ones
        dy = A * far * (np.sin(K * p - ph) + np.sin(ph)) * .6 + far * 1.6 * (np.sin(u - 9 * p + c) - np.sin(u + c)); dx = far * 2.2 * (np.sin(z + 5 * p) - np.sin(z))
        g = 1 + LI * (np.cos(ph) - np.cos(K * p - ph)) * d ** .3 * sea + .35 * lit * (np.sin(4 * p + rnd) - np.sin(rnd)); s = cv2.remap(base, X - dx * m, Y - dy * m, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        a[t] = u8(a[t] * (1 - q) + s * g[..., None] * cv2.resize(np.clip(slow(a[t]) / b0, .6, 1.8), (W, H), interpolation=cv2.INTER_CUBIC) * q)
    return np.roll(a, sh, 2)


def smoothstep(x): return x * x * (3 - 2 * x)


def flow_of(a, b, P=64):
    """Optical flow a -> b of two panoramas, in full-size pixels."""
    g = lambda x: cv2.cvtColor(cv2.resize(np.hstack([x[:, -P:], x, x[:, :P]]), None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    v = cv2.GaussianBlur(cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(g(a), g(b), None), (0, 0), 3) * 2; return cv2.resize(v, (a.shape[1] + 2 * P, a.shape[0]))[:, P:-P]


def morph(a, b, s, still=False):
    if still: return u8(a * (1 - s) + b * (1. * s))
    yy, xx = np.mgrid[0:a.shape[0], 0:a.shape[1]].astype(np.float32); warp = lambda x, v: cv2.remap(x, xx + v[..., 0], yy + v[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP).astype(np.float32)
    ab, ba = flow_of(a, b), flow_of(b, a); return u8(warp(a, ba * s) * (1 - s) + warp(b, ab * (1 - s)) * (1. * s))


def jumps(a):
    f = [cv2.resize(x, (512, 256), interpolation=cv2.INTER_AREA).astype(np.float32) for x in a]; d = np.array([np.abs(y - x).mean() for x, y in zip(f, f[1:] + f[:1])])
    r = d / (np.array([np.median(np.roll(d, 6 - i)[:13]) for i in range(len(d))]) + .3); return [(int(i), round(float(d[i]), 2), round(float(r[i]), 2)) for i in np.argsort(-r)[:3]]


def melt(a, cut_, K, how=None):
    T, c, K = len(a), int(cut_), int(K); src = a.copy()
    for i in range(c - K + 1, c + 1): a[i % T] = morph(src[i % T], src[(2 * c + 1 - i if i < c else c + 1) % T], smoothstep((i - (c - K)) / (K + 1)), how == 'still')
    return a


def gap(a, A, B):
    T, A = len(a), int(A); m = int(B - A) % T; x, y = a[A].copy(), a[int(B)].copy()
    for j in range(1, m): a[(A + j) % T] = morph(x, y, j / m)
    return a


def tone(a, cut_, K, P=256):
    T, c, K = len(a), int(cut_), int(K); m = lambda *i: np.mean([a[k % T].astype(np.float32) for k in i], 0); d = np.clip(m(c + 1, c + 2) - m(c, c - 1), -40, 40)
    d = cv2.GaussianBlur(np.hstack([d[:, -P:], d, d[:, :P]]), (0, 0), 28)[:, P:-P]; rng = np.random.default_rng(0)
    for i in range(c - K + 1, c + 1): a[i % T] = u8(a[i % T] + d * smoothstep((i - (c - K)) / (K + 1)) + rng.random((*d.shape[:2], 1), np.float32) - .5)
    return a


def end(a, last, K, q=12):
    T, h, w = a.shape[:3]; last, K = int(last), int(K); g = lambda x: cv2.cvtColor(cv2.resize(x, (w // 2, h // 2), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    v = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(g(a[0]), g(a[q]), None) / q * 2; v = np.dstack([cv2.GaussianBlur(cv2.resize(cv2.medianBlur(v[..., i].astype(np.float32), 5), (w, h)), (0, 0), 24) for i in (0, 1)])
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32); sky = np.clip((h * .495 - yy) / (h * .02), 0, 1)[..., None]                                                           # the ground: the first frames backwards
    for i in range(last - K + 1, T):
        t = T - i; s = cv2.remap(a[0], xx + v[..., 0] * t * sky[..., 0], yy + v[..., 1] * t * sky[..., 0], cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP).astype(np.float32); k = smoothstep(min(1, (i - (last - K)) / K))
        a[i] = u8(a[i] * (1 - k) + (s * sky + a[t].astype(np.float32) * (1 - sky)) * k)
    return a


def step_field(a, deg=24, reach=26, most=14):
    """What to add to a picture (float RGB) whose strip of +-deg round the ends, wider at the poles, was repainted with a slightly different tone."""
    h, w = a.shape[:2]; a = a.astype(np.float32); lat = (np.arange(h) + .5) / h * np.pi - np.pi / 2; half = np.minimum(deg / np.cos(lat), 34) / 360 * w; px = w / 2048; n, g, o6, F = int(14 * px), int(21 * px), int(6 * px), np.zeros_like(a)
    b = cv2.GaussianBlur(a, (0, 0), 1.2 * px); q = np.arange(n); Y = np.arange(h)[:, None]; r1, r2 = int(22 * h / 1024), int(16 * h / 1024); k = np.hanning(2 * r2 + 3)[1:-1]; k /= k.sum()
    for side in (1, -1):                                                                                                                                                     # the border right of the line, then left of it
        c = (half if side == 1 else w - half).round().astype(int); s = (np.median(b[Y, (c[:, None] + side * (q - o6)) % w], 1) - np.median(b[Y, (c[:, None] - side * (g + q)) % w], 1)).astype(np.float32)
        s = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(s, ((r1, r1), (0, 0)), 'reflect'), 2 * r1 + 1, 0), -1); s = np.stack([np.convolve(np.pad(s[:, i], r2, 'edge'), k, 'valid') for i in range(3)], 1)
        s = np.sign(s) * np.clip(np.abs(s) - .3, 0, most); x = (np.arange(w)[None] + .5 - c[:, None]) * side; x = (x + w / 2) % w - w / 2 + 14 * px                             # x = 0: the middle of the fade of the join
        fade = lambda d: .5 * (np.cos(np.minimum(d / (reach / 360 * w), 1) * np.pi) + 1); t = np.clip(x / (13 * px) + .5, 0, 1); F += ((1 - t) * fade(np.maximum(-x, 0)) * .5 - t * fade(np.maximum(x, 0)) * .5)[..., None] * s[:, None]
    return F


def seam(a, how=None):
    x = a[..., ::-1]; L = len(x); g = np.random.default_rng(0).random(x.shape[1:], np.float32); y = np.empty_like(a)
    if how == 'still': F = step_field(np.median(x[::12], 0)); S, K = [F], 1
    else: K = 17; S = [step_field(np.median(x[[int(k * L / K + q) % L for q in range(-12, 13, 3)]], 0), most=22) for k in range(K)]; S = [(S[k - 1] + 2 * S[k] + S[(k + 1) % K]) / 4 for k in range(K)]
    for t in range(L): k = int(t * K / L); u = t * K / L - k; y[t] = (x[t] + (S[0] if K == 1 else S[k] * (1 - u) + S[(k + 1) % K] * u) + g).clip(0, 255).astype(np.uint8)[..., ::-1]
    return y


def picture(f):
    """The same tone step in a 360 degree picture (out/pano_iris/<name>.png), before it is filmed."""
    a = cv2.imread(f); cv2.imwrite(f, (a + step_field(a) + np.random.default_rng(0).random(a.shape, np.float32)).clip(0, 255).astype(np.uint8)); print(f, flush=True)


KINDS = dict(median=median, freeze=freeze, soften=soften, unstrobe=unstrobe, despeck=despeck, spots=spots, swell=swell, melt=melt, gap=gap, tone=tone, end=end, seam=seam)


def number(x):
    try: return float(x)
    except ValueError: return x


def repair(name, kind, *args):
    f = FILMS / f'{name}.mkv'; old = load(f); new = KINDS[kind](old.copy(), *map(number, args)); t = f.with_suffix('.new.mkv'); save(t, new); keep = ROOT / 'out/old_h3' / kind; keep.mkdir(parents=True, exist_ok=True)
    step = lambda a: round(float(np.abs(np.diff(a[:, ::4, ::4].astype(np.float32), axis=0)).mean()), 2); os.replace(f, keep / f.name); os.replace(t, f); print(name, kind, *args, '| mean step per frame before, after:', step(old), step(new), flush=True)


if __name__ == '__main__':
    if len(sys.argv) < 3 or sys.argv[1] not in (*KINDS, 'recorded', 'jumps', 'picture'): sys.exit(__doc__)
    if sys.argv[1] == 'picture': [picture(f) for f in sys.argv[2:]]; sys.exit()
    if sys.argv[1] == 'jumps': sys.exit('\n'.join(f'{n} {jumps(load(FILMS / (n + ".mkv")))}' for n in sys.argv[2:]))
    if sys.argv[1] != 'recorded': repair(sys.argv[2], sys.argv[1], *sys.argv[3:]); sys.exit()
    takes = json.loads((ROOT / 'jobs/film_takes.json').read_text())
    for n in sys.argv[2:]:
        for r in takes[n].get('repairs', []): repair(n, *r.split())
