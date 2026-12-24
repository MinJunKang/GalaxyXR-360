"""8K 360 photo + its looping ambience -> 8192x4096 HEVC still video with sound and spherical metadata (type 1, plays in any
360 player and in the app). The same 4 s are encoded once and repeated as they are, at 24 fps: the player loops a still video
with fewer frames per second badly. Audio loops to fill the clip; without --seconds the clip is as long as the sound.
  photo8k_sound.py PHOTO_8K.png AUDIO OUT.mp4 [--seconds 30]
  photo8k_sound.py --all [--only NAME,NAME]      every scene of jobs/pano_photos.json: out/pano8k + out/pano_sound -> out/mp4/photo/NAME.mp4"""
import argparse, json, subprocess, sys
from pathlib import Path
from PIL import Image
ROOT = Path('/workspace/code/pano_xr'); Image.MAX_IMAGE_PIXELS = None
FPS, GOP = 24, 96


def seconds_of(f):
    return float(subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', str(f)], capture_output=True, text=True, check=True).stdout)


def still_mp4(photo, audio, out, seconds=0):
    out.parent.mkdir(parents=True, exist_ok=True); tmp, part = out.with_suffix('.noMeta.mp4'), out.with_suffix('.part.mp4'); n = round((seconds or seconds_of(audio)) * FPS)
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-loop', '1', '-framerate', str(FPS), '-i', str(photo), '-frames:v', str(GOP), '-vf', 'scale=out_color_matrix=bt709:out_range=tv',
                    '-c:v', 'libx265', '-preset', 'medium', '-pix_fmt', 'yuv420p', '-tag:v', 'hvc1',
                    '-x265-params', f'keyint={GOP}:min-keyint={GOP}:bframes=0:open-gop=0:level-idc=6.0:high-tier=1:vbv-maxrate=200000:vbv-bufsize=200000:'
                    'crf=21:ipratio=4:'                                                  # one fine picture, then nothing new: frames refined later would flicker every 4 s
                    'colorprim=bt709:transfer=bt709:colormatrix=bt709:range=limited:log-level=error:pools=24', str(part)], check=True)
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-stream_loop', '-1', '-i', str(part), '-stream_loop', '-1', '-i', str(audio), '-map', '0:v', '-map', '1:a', '-c:v', 'copy', '-tag:v', 'hvc1',
                    '-frames:v', str(n), '-t', str(n / FPS), '-c:a', 'aac', '-b:a', '256k', '-movflags', '+faststart', str(tmp)], check=True)
    subprocess.run([sys.executable, '-m', 'spatialmedia', '-i', str(tmp), str(part)], cwd=ROOT / 'spatial-media', check=True, stdout=subprocess.DEVNULL)
    assert part.stat().st_size > 0.9 * tmp.stat().st_size
    Image.open(photo).convert('RGB').resize((1024, 512), Image.LANCZOS).save(out.with_suffix('.thumb.jpg'), quality=88); part.rename(out); tmp.unlink()      # the clip last: --all skips what exists
    print('OK', out, round(out.stat().st_size / 1e6, 1), 'MB', n / FPS, 's', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('files', nargs='*', metavar='PHOTO AUDIO OUT'); ap.add_argument('--seconds', type=int, default=0); ap.add_argument('--all', action='store_true'); ap.add_argument('--only', default='')
    a = ap.parse_args()
    if a.all:
        only = set(filter(None, a.only.split(',')))
        for j in json.loads((ROOT / 'jobs/pano_photos.json').read_text()):
            p, s, o = ROOT / f"out/pano8k/{j['name']}.png", ROOT / f"out/pano_sound/{j['name']}.wav", ROOT / f"out/mp4/photo/{j['name']}.mp4"
            if (not only or j['name'] in only) and p.exists() and s.with_suffix('.json').exists() and not o.exists(): still_mp4(p, s, o, a.seconds)
    else: still_mp4(Path(a.files[0]).resolve(), Path(a.files[1]).resolve(), Path(a.files[2]).resolve(), a.seconds)
