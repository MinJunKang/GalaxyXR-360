"""8K 360 photos with Kandinsky ImageSR 2.0 (one diffusion step): panorama x4, then Lanczos down to 8192x4096. Replaces SeedVR2 here:
on halved test panoramas it comes closer to the original (LPIPS 0.17 against 0.34) and keeps leaves and bricks sharp.
The ERP is wrap-padded left/right before upscaling so the 0/360 deg seam gets real neighbours, then cropped back.
  env_flux3/bin/python scripts/pano_photo8k.py [--only NAME,NAME] [--shard 0/2] [--photos] [--creativity 2]
Input: out/pano_iris/NAME.png of the scenes in jobs/pano_photos.json. Output: out/pano8k/NAME.png (skips finished ones), with --photos
also the app photo out/photos/app8k/NAME.jpg (GPano) and its thumbnail, unless that photo exists already.
--creativity 0-8: how much detail the model may invent. One file: pano_photo8k.py --file IN.png OUT.png"""
import argparse, json, sys, time
from pathlib import Path
import torch
from PIL import Image
ROOT = Path('/workspace/code/pano_xr'); sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'kandinsky-image-sr/src')]
Image.MAX_IMAGE_PIXELS = None


def upscale(pipe, im, creativity, P=128):
    w, h = im.size; x = Image.new('RGB', (w + 2 * P, h)); x.paste(im.crop((w - P, 0, w, h)), (0, 0)); x.paste(im, (P, 0)); x.paste(im.crop((0, 0, P, h)), (P + w, 0))
    y = pipe(x, upscale_factor=4, creativity=creativity).images[0]
    return y.crop((4 * P, 0, 4 * (P + w), 4 * h)).resize((8192, 4096), Image.LANCZOS)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--jobs', default='jobs/pano_photos.json'); ap.add_argument('--only', default='', help='comma separated job names')
    ap.add_argument('--shard', default='0/1', help='i/n: every n-th job from i'); ap.add_argument('--photos', action='store_true', help='also write the finished app photos')
    ap.add_argument('--creativity', type=int, default=2); ap.add_argument('--file', nargs=2, metavar=('IN', 'OUT')); a = ap.parse_args()
    i, n = map(int, a.shard.split('/')); only = set(filter(None, a.only.split(','))); src, dst = ROOT / 'out/pano_iris', ROOT / 'out/pano8k'; app = ROOT / 'out/photos'
    if a.file: work = [(Path(a.file[0]), Path(a.file[1]), None)]
    else:
        jobs = [j for j in json.loads((ROOT / a.jobs).read_text()) if not only or j['name'] in only][i::n]
        work = [(src / f"{j['name']}.png", dst / f"{j['name']}.png", j['name'] if a.photos else None) for j in jobs]
        for d in (dst, app / 'app8k', app / 'thumbs'): d.mkdir(parents=True, exist_ok=True)
    todo = lambda o, p: not o.exists() or bool(p) and not (app / 'app8k' / f'{p}.jpg').exists()
    work = [(s, o, p) for s, o, p in work if s.exists() and todo(o, p)]
    if not work: return print('DONE nothing to do', flush=True)
    from kandinsky_image_sr import KandinskyImageSRPipeline
    from photo_gen import save_jpeg_gpano
    pipe = KandinskyImageSRPipeline.from_pretrained(ROOT / 'model-cache/Kandinsky-ImageSR-2.0', dtype=torch.bfloat16).to('cuda'); pipe.set_progress_bar_config(disable=True)
    for s, o, p in work:
        t0 = time.time()
        if a.file or not o.exists():
            im = upscale(pipe, Image.open(s).convert('RGB'), a.creativity); tmp = o.with_suffix('.tmp'); im.save(tmp, 'PNG', compress_level=1); tmp.rename(o)
        else: im = Image.open(o).convert('RGB')
        if p and not (app / 'app8k' / f'{p}.jpg').exists():
            im.resize((1024, 512), Image.LANCZOS).save(app / 'thumbs' / f'{p}.jpg', quality=88); save_jpeg_gpano(im, app / 'app8k' / f'{p}.jpg', 92)
        print('PANO8K', json.dumps(dict(out=str(o), photo=p, size=im.size, sec=round(time.time() - t0, 1))), flush=True)
    print('DONE', len(work), flush=True)


if __name__ == '__main__': main()
