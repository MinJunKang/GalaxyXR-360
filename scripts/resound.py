"""Another sound for finished moving clips whose own sound did not come out: H3 sometimes makes a low rumble or a crackle of a very quiet scene, and CLAP finds it far from the wished sound.
sound_ltx.py makes a 12 s ring for the scene, here it is brought to the length of the clip and put under the picture, which stays as it is. The better of the two sounds is kept.
  env_flux3/bin/python scripts/resound.py [--only lake_dawn_v1,...] [--below 0.25]
Changes out/mp4/video/NAME.mp4 and .json; the new sounds are in out/video_sound."""
import argparse, json, subprocess, sys
from pathlib import Path
import numpy as np
ROOT = Path('/workspace/code/pano_xr'); sys.path.insert(0, str(ROOT / 'scripts'))
from sound_ltx import clap, good, save_level
VIDEO, SOUND = ROOT / 'out/mp4/video', ROOT / 'out/video_sound'


def fit(wav, n, fade=48000):
    """The ring [samples, 2] with n samples, still a ring: cut, with a second of cross-fade, or stretched if it is almost as long."""
    if n + fade <= len(wav): c = (np.arange(fade) + .5)[:, None] / fade * np.pi / 2; return np.concatenate([wav[:fade] * np.sin(c) + wav[n:n + fade] * np.cos(c), wav[fade:n]]).astype(np.float32)
    return np.fft.irfft(np.fft.rfft(wav, axis=0)[:n // 2 + 1], n, 0).astype(np.float32) * (n / len(wav))


def swap(mp4, wav):
    """The clip with another sound; the picture is copied. Replaces the file when it is complete."""
    tmp, new = mp4.with_suffix('.noMeta.mp4'), mp4.with_suffix('.new.mp4')
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(mp4), '-i', str(wav), '-map', '0:v', '-map', '1:a', '-c:v', 'copy', '-tag:v', 'hvc1', '-c:a', 'aac', '-b:a', '384k', '-shortest', '-movflags', '+faststart', str(tmp)], check=True)
    subprocess.run([sys.executable, '-m', 'spatialmedia', '-i', str(tmp), str(new)], cwd=ROOT / 'spatial-media', check=True, stdout=subprocess.DEVNULL)
    assert new.stat().st_size > .9 * mp4.stat().st_size; new.rename(mp4); tmp.unlink()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--only', default='', help='comma separated clip names'); ap.add_argument('--below', type=float, default=.25, help='CLAP match'); a = ap.parse_args(); only = set(filter(None, a.only.split(',')))
    jobs = {j['name']: j for j in json.loads((ROOT / 'jobs/pano_videos.json').read_text())}; clips = {f.stem: json.loads(f.read_text()) for f in sorted(VIDEO.glob('*_v?.json')) if not only or f.stem in only}
    clips = {n: i for n, i in clips.items() if 'resound' not in i and (only or i['clap']['match'] < a.below or not i['clap']['ok'])}
    if not clips: return print('DONE nothing to do', flush=True)
    subprocess.run([sys.executable, str(ROOT / 'scripts/sound_ltx.py'), '--jobs', 'jobs/pano_videos.json', '--out', str(SOUND.relative_to(ROOT)), '--seconds', '12', '--only', ','.join(clips)], check=True)
    for n, i in clips.items():
        s = json.loads((SOUND / f'{n}.json').read_text()); old = i['clap']; i['resound'] = better = good(s) > good(old)
        if better:
            wav = np.frombuffer(subprocess.run(['ffmpeg', '-v', 'error', '-i', str(SOUND / f'{n}.wav'), '-f', 'f32le', '-'], capture_output=True, check=True).stdout, np.float32).reshape(-1, 2); t = SOUND / f'{n}.clip.wav'
            i['lufs'] = save_level(fit(wav, i['frames'] * 2000), t); c = clap(t, jobs[n]['forbid'], jobs[n]['sound']); i['clap'] = {k: c[k] for k in old}; swap(VIDEO / f'{n}.mp4', t); t.unlink()
        (VIDEO / f'{n}.json').write_text(json.dumps(i, indent=1, ensure_ascii=False)); print('RESOUND', n, better, old['match'], '->', i['clap']['match'], flush=True)
    print('DONE', len(clips), flush=True)


if __name__ == '__main__': main()
