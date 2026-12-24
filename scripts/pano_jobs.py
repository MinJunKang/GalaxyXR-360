"""Job lists of the two kinds of 8K clips. Photo K and video K of a theme show the same scene.
  jobs/pano_photos.json: the new scenes (_p3/_p4 of content/new_scenes.py), generated as panoramas -> still clips with sound (type 1)
  jobs/pano_videos.json: every photo in motion, <theme>_pK -> <theme>_vK, one of every theme first (type 2)
  python3 scripts/pano_jobs.py"""
import json, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'content'))
from new_scenes import N
from photo_motions import M
from photo_sounds import P

PEOPLE = re.compile(r'\b(people|crowds?|monks?|m[ae]n|wom[ae]n|children|divers?|astronauts?|knights?|villagers|merchants?|vendors?|riders?|'
                    r'wizards?|sailors?|dancers|townspeople|soldiers?|voices|chatter|footsteps)\b')
J = ROOT / 'jobs'
old = json.load(open(J / 'photo360_jobs.json')); themes = {t['id']: t['ko'] for t in json.load(open(J / 'themes.json'))}
assert list(M) == list(old) == list(P), 'photo names differ between the content files'

photos, videos = [], []
for i, (name, (ko, caption, motion, sound, forbid)) in enumerate(N.items()):
    photos.append(dict(name=name, theme=name[:-3], ko=ko, seed=5000 + i, caption=caption, motion=motion, sound=sound, forbid=forbid, people=False))
for name, motion in M.items():
    caption = old[name]['caption'].removeprefix('standing ')      # read literally by the new models: a person stands in the scene
    videos.append(dict(name=f'{name[:-3]}_v{name[-1]}', theme=name[:-3], ko=f'{themes[name[:-3]]} {name[-1]}', photo=name, seed=old[name]['seed'], caption=caption,
                       motion=motion, sound=P[name][0], forbid=P[name][1], people=bool(PEOPLE.search(' '.join((caption, motion, P[name][0]))))))
videos += [dict(name=f"{p['theme']}_v{p['name'][-1]}", theme=p['theme'], ko=p['ko'], photo=p['name'], **{k: p[k] for k in ('seed', 'caption', 'motion', 'sound', 'forbid', 'people')}) for p in photos]
videos.sort(key=lambda j: j['name'][-1])                          # one of every theme first
for f, jobs in (('pano_photos.json', photos), ('pano_videos.json', videos)):
    json.dump(jobs, open(J / f, 'w'), ensure_ascii=False, indent=1); print('DONE', f, len(jobs), 'jobs,', sum(j['people'] for j in jobs), 'with people')
