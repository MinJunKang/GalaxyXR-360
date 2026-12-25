"""Job lists of the two kinds of 8K clips. Photo K and video K of a theme show the same scene.
  jobs/pano_photos.json: the new scenes (_p3/_p4 of content/new_scenes.py), generated as panoramas -> still clips with sound (type 1)
  jobs/pano_videos.json: every photo in motion, <theme>_pK -> <theme>_vK, one of every theme first (type 2); then the 70 scenes of content/extra_scenes.py
  jobs/extra_photos.json: the panoramas for those 70, and jobs/photo_src_r6_captions.json: three pictures of the view ahead for each one that iris-360 is weak at
  env_flux3/bin/python scripts/pano_jobs.py"""
import json, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'content'))
from extra_scenes import AS_IS, E, FLUX, REDO
from flux3_gen import CAMERA
from moves import V
from new_scenes import N
from photo_motions import M
from photo_sounds import P

PEOPLE = re.compile(r'\b(people|crowds?|monks?|m[ae]n|wom[ae]n|children|divers?|astronauts?|knights?|villagers|merchants?|vendors?|riders?|'
                    r'wizards?|sailors?|dancers|townspeople|soldiers?|voices|chatter|footsteps)\b')
J = ROOT / 'jobs'
old = json.load(open(J / 'photo360_jobs.json')); themes = {t['id']: t['ko'] for t in json.load(open(J / 'themes.json'))}
assert list(M) == list(old) == list(P), 'photo names differ between the content files'

def scenes(table, seed): return [dict(name=name, theme=name[:-3], ko=ko, seed=seed + i, caption=caption, motion=motion, sound=sound, forbid=forbid, people=False)
                                 for i, (name, (ko, caption, motion, sound, forbid)) in enumerate(table.items())]


def as_is(name, motion): return {'prompt': motion} if name in AS_IS or motion[0].isupper() else {}      # a motion written in sentences goes to H3 as it is
def moving(p): return dict(name=f"{p['theme']}_v{p['name'][-1]}", theme=p['theme'], ko=p['ko'], photo=p['name'], **{k: p[k] for k in ('seed', 'caption', 'motion', 'sound', 'forbid', 'people')}, **as_is(p['name'], p['motion']))


def ahead(caption):
    """The panorama caption as the text of a plain picture of what is ahead."""
    place, front, around = (re.match(r'(.*?); ahead (.*?); all around (.*?);', caption) or sys.exit(f'no "ahead" and "all around": {caption}')).groups(); return f'{CAMERA}{place[0].upper()}{place[1:]}. In front {front}. Around it {around}.'


photos, videos, extra, redo = scenes(N, 5000), [], scenes(E, 7000), {p['name']: p for p in scenes(REDO, 7900)}
for name, motion in M.items():
    if name in redo: videos.append(moving(redo[name]) | dict(photo=f'{name}_new')); continue
    caption = old[name]['caption'].removeprefix('standing ')      # read literally by the new models: a person stands in the scene
    videos.append(dict(name=f'{name[:-3]}_v{name[-1]}', theme=name[:-3], ko=f'{themes[name[:-3]]} {name[-1]}', photo=name, seed=old[name]['seed'], caption=caption,
                       motion=motion, sound=P[name][0], forbid=P[name][1], people=bool(PEOPLE.search(' '.join((caption, motion, P[name][0])))), **as_is(name, motion)))
videos += [moving(p) for p in photos]
videos.sort(key=lambda j: j['name'][-1])                          # one of every theme first
videos += sorted((moving(p) for p in extra), key=lambda j: j['name'][-1])
for j in videos:                                                  # the text written while looking at the finished panorama replaces everything else about the motion
    if j['name'] in V: j.pop('prompt', None); j['moves'] = V[j['name']]
S = J / 'photo_src_r6_captions.json'                             # what is there stays: some were written again after a look at the picture
json.dump({f"{p['name']}_{k}": dict(seed=p['seed'] + 100 * k, caption=ahead(p['caption'])) for p in [p for p in extra if p['name'] in FLUX] + [p | dict(name=f'{n}_new') for n, p in redo.items()] for k in range(3)} | (json.load(open(S)) if S.exists() else {}), open(S, 'w'), ensure_ascii=False, indent=1)
for f, jobs in (('pano_photos.json', photos), ('pano_videos.json', videos), ('extra_photos.json', extra)):
    json.dump(jobs, open(J / f, 'w'), ensure_ascii=False, indent=1); print('DONE', f, len(jobs), 'jobs,', sum(j['people'] for j in jobs), 'with people')
