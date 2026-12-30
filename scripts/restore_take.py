"""Makes an earlier try the film of its scene: pano_video_h3.py keeps every try in out/pano_h3/tries/<name>_<seed>.mp4, and an older one is often better than the last.
  env_flux3/bin/python scripts/restore_take.py NAME:SEED ...
Its measured values come from the json of the film that is there now or of one that was put aside in out/old_h3/*/, the sound is that of the same film. Writes out/pano_h3/NAME.mkv, .wav and .json with ok = true: whoever restores a try has looked at it (look_clip.py)."""
import json, shutil, subprocess, sys
from pathlib import Path
ROOT = Path('/workspace/code/pano_xr'); FILMS = ROOT / 'out/pano_h3'

if len(sys.argv) < 2: sys.exit(__doc__)
for a in sys.argv[1:]:
    n, s = a.split(':'); s = int(s); t = FILMS / f'tries/{n}_{s}.mp4'
    found = [(f, i, c) for f in [FILMS / f'{n}.json', *sorted((ROOT / 'out/old_h3').glob(f'*/{n}.json'), key=lambda f: -f.stat().st_mtime)] if f.exists() for i in [json.loads(f.read_text())] for c in [i, *(i.get('tries') or [])] if isinstance(c, dict) and c.get('seed') == s]
    if not t.exists() or not found: print('NO SUCH TRY', a, flush=True); continue
    f, i, c = found[0]; info = {**i, **{k: v for k, v in c.items() if k in i and k not in ('name', 'tries')}, 'seed': s, 'ok': True, 'from_try': f'tries/{t.name}', 'sound_of': str(f.relative_to(ROOT).with_suffix('.wav'))}
    subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', str(t), '-c:v', 'ffv1', '-level', '3', '-g', '1', '-slices', '16', '-pix_fmt', 'bgr0', '-an', str(FILMS / f'{n}.new.mkv')], check=True); (FILMS / f'{n}.new.mkv').replace(FILMS / f'{n}.mkv')
    if f.parent != FILMS: shutil.copy2(f.with_suffix('.wav'), FILMS / f'{n}.wav')
    (FILMS / f'{n}.json').write_text(json.dumps(info, indent=1, ensure_ascii=False)); print('OK', a, {k: info.get(k) for k in ('like', 'flick', 'calm', 'frames')}, info['sound_of'], flush=True)
