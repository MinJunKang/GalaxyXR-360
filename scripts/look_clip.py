"""Pictures and numbers for judging raw films (out/pano_h3/<name>.mkv, or any video file) by eye. The automatic check of pano_video_h3.py refuses many good films (sails, crowds, falling snow), so its `ok` is only a hint.
  env_flux3/bin/python scripts/look_clip.py jump FILM ...                      how much a film jumps from frame to frame: share of the picture, strength, ratio |f(t+1)-f(t)| / |f(t+4)-f(t)|. Smooth motion .3-.5, a new picture every frame -> 1
  env_flux3/bin/python scripts/look_clip.py sharp FILM ...                     how sharp a film stays compared with its first frame: whole picture, lower half. Below about .6 it goes out of focus
  env_flux3/bin/python scripts/look_clip.py strip OUT.jpg FILM ...             11 moments of the whole panorama and a map of where it flickers
  env_flux3/bin/python scripts/look_clip.py worst OUT.jpg FILM ...             six frames in a row at the place that jumps most
  env_flux3/bin/python scripts/look_clip.py seq OUT.jpg X0 Y0 X1 Y1 STEP FILM:START ...     12 frames of a box (shares of the picture), STEP apart: also to find the box for repair_clip.py"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2, numpy as np
FILMS = Path('/workspace/code/pano_xr/out/pano_h3'); AREA = cv2.INTER_AREA


def frames(f, size=None, gray=False):
    v = cv2.VideoCapture(f if '/' in f else str(FILMS / f'{f}.mkv')); a = []
    while (x := v.read())[0]: x = cv2.cvtColor(x[1], cv2.COLOR_BGR2GRAY) if gray else x[1]; a.append(cv2.resize(x, size, interpolation=AREA) if size else x)
    return np.stack(a)


def name(f): return Path(f).stem


def text(x, s): return cv2.putText(x.copy(), str(s), (4, 18), 0, .5, (0, 0, 255), 1)


def jump(f):
    a = frames(f, (384, 192), True).astype(np.float32); g = lambda d: cv2.resize(d.mean(0), (48, 24), interpolation=AREA); w = np.repeat(np.sin((np.arange(24) + .5) / 24 * np.pi)[:, None], 48, 1)
    m1, m4 = g(np.abs(a[1:-3] - a[:-4])), g(np.abs(a[4:] - a[:-4])); r = m1 / (m4 + .1); bad = (m1 > 5) & (r > .6); return name(f), 'share', round(float((bad * w).sum() / w.sum()), 3), 'strength', round(float(m1[bad].mean()) if bad.any() else 0, 1), 'ratio', round(float(r[bad].mean()) if bad.any() else 0, 2)


def sharp(f):
    L = np.abs(np.stack([cv2.Laplacian(x, cv2.CV_32F) for x in frames(f, gray=True)[::10]])); r = np.stack([L.mean((1, 2)), L[:, L.shape[1] // 2:].mean((1, 2))], 1); q = np.quantile(r[1:] / r[0], .1, axis=0); return name(f), 'picture', round(float(q[0]), 2), 'lower half', round(float(q[1]), 2)


def strip(f):
    a = frames(f, (768, 384)); g = a.astype(np.float32).mean(-1); d = np.abs(np.diff(g, 2, axis=0)); t = d.mean((1, 2)); top = [(int(i) + 1, round(float(t[i]), 2)) for i in np.argsort(-t)[:6]]; print(name(f), len(a), 'frames, second difference', t.mean().round(2), 'largest at', top)
    T = [text(cv2.resize(a[k], (480, 240)), f'{name(f)} {k}') for k in np.linspace(0, len(a) - 1, 13)[:11].astype(int)] + [cv2.resize(cv2.applyColorMap(np.clip(d.max(0) * 3, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO), (480, 240))]
    return np.vstack([np.hstack(T[k:k + 4]) for k in (0, 4, 8)])


def worst(f):
    a = frames(f); H, W = a.shape[1:3]; s = np.stack([cv2.resize(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), (384, 192), interpolation=AREA) for x in a]).astype(np.float32); d = np.abs(s[1:] - s[:-1]); far = np.abs(s[4:] - s[:-4]).mean(0); m = cv2.GaussianBlur(d.mean(0), (0, 0), 6)
    m = m * np.clip(m / (cv2.GaussianBlur(far, (0, 0), 6) + .1) - .45, 0, 1); y, x = np.unravel_index(m[20:172].argmax(), (152, 384)); y += 20; t = int(d[:, max(0, y - 15):y + 15, max(0, x - 15):x + 15].mean((1, 2))[2:-4].argmax()) + 2
    cy, cx = min(max(int(y * H / 192), 135), H - 135), min(max(int(x * W / 384), 160), W - 160); return np.hstack([text(a[k][cy - 135:cy + 135, cx - 160:cx + 160], f'{name(f)} {k} ({cx / W:.2f},{cy / H:.2f})') for k in range(t - 2, t + 4)])


def seq(f, box, step):
    f, t = f.rsplit(':', 1); a = frames(f); H, W = a.shape[1:3]; x0, y0, x1, y1 = box; T = [text(cv2.resize(a[k % len(a)][int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W)], (320, int(320 * (y1 - y0) * H / ((x1 - x0) * W))), interpolation=AREA), f'{name(f)} {k % len(a)}') for k in range(int(t), int(t) + 12 * step, step)]
    return np.vstack([np.hstack(T[:6]), np.hstack(T[6:])])


if __name__ == '__main__':
    kind, q = (sys.argv + [''])[1], sys.argv[2:]
    if kind in ('jump', 'sharp') and q:
        cv2.setNumThreads(2)
        with ProcessPoolExecutor(8) as e:
            for r in e.map({'jump': jump, 'sharp': sharp}[kind], q): print(*r, flush=True)
    elif kind in ('strip', 'worst') and len(q) > 1: cv2.imwrite(q[0], np.vstack([{'strip': strip, 'worst': worst}[kind](f) for f in q[1:]]))
    elif kind == 'seq' and len(q) > 6: cv2.imwrite(q[0], np.vstack([seq(f, list(map(float, q[1:5])), int(q[5])) for f in q[6:]]))
    else: sys.exit(__doc__)
