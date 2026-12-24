"""360 panoramas (3200x1600, equirectangular) straight from the scene captions with iris-360 (9B, FLUX.2 klein base fine-tune).
Replaces FLUX 3 klein + the FLUX.2 outpaint LoRA for new scenes: the whole sphere is generated at once, so there is no
flat first frame to outpaint around. Its prompt enhancer writes the scene out by direction (ahead, right, behind, left,
overhead, underfoot); the text it used is kept next to the image.
  env_iris/bin/python scripts/pano_image_iris.py [--only NAME,NAME] [--shard 0/2] [--out out/pano_iris]
Input: jobs/pano_photos.json (scripts/pano_jobs.py). One load serves every scene: ~61 GB VRAM."""
import argparse, json, re, time
from pathlib import Path
ROOT = Path('/workspace/code/pano_xr')

# the enhancer places an observer: "The observer stands on the rock, their feet soaked in water" also paints that person
BODY = re.compile(r"(?i),?(?: with)? (?:their|his|her|the observer's) (?:bare )?(?:feet|foot|boots|shoes|legs|hands?|body|head)\b[^,.;]*")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--jobs', default='jobs/pano_photos.json'); ap.add_argument('--out', default='out/pano_iris')
    ap.add_argument('--only', default='', help='comma separated job names'); ap.add_argument('--shard', default='0/1', help='i/n: every n-th job from i')
    ap.add_argument('--seed_add', type=int, default=0, help='another picture of the same scene'); ap.add_argument('--no_enhance', action='store_true')
    a = ap.parse_args()
    out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True); i, n = map(int, a.shard.split('/')); only = set(filter(None, a.only.split(',')))
    jobs = [j for j in json.loads((ROOT / a.jobs).read_text()) if not only or j['name'] in only]
    if miss := only - {j['name'] for j in jobs}: raise SystemExit(f'not in {a.jobs}: {sorted(miss)}')
    jobs = [j for j in jobs[i::n] if not (out / (j['name'] + '.png')).exists()]
    if not jobs: return print('DONE nothing to do', flush=True)
    from iris360 import Iris360Pipeline
    pipe = Iris360Pipeline.from_pretrained(ROOT / 'model-cache/iris-360', variant='dev', precision='bf16')
    writer = pipe.model.enhancer.writer; write = writer.write; writer.write = lambda *x, **k: BODY.sub('', write(*x, **k))
    for j in jobs:
        t = time.time()
        r = pipe(j['caption'], seed=j['seed'] + a.seed_add, no_people=not j['people'], enhance=not a.no_enhance)
        info = dict(name=j['name'], seed=j['seed'] + a.seed_add, size=[r.width, r.height], sec=round(time.time() - t, 1), caption=j['caption'], prompt=r.prompt.text)
        (out / (j['name'] + '.json')).write_text(json.dumps(info, indent=1, ensure_ascii=False))
        r.save(out / (j['name'] + '.png'))      # last, so an existing image means the scene is complete
        print('IMAGE', j['name'], info['sec'], 's', flush=True)
    print('DONE', len(jobs), flush=True)


if __name__ == '__main__': main()
