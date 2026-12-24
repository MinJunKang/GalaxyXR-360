"""take(folder, name): True if this clip is still to be made and no other process is at it. So every GPU can work on the same list."""
import fcntl
LOCKS = []


def take(folder, name):
    if (folder / f'{name}.json').exists(): return False
    d = folder.parent / 'locks'; d.mkdir(parents=True, exist_ok=True); f = open(d / f'{folder.name}_{name}', 'w')
    try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)                                   # goes with the process, so a stopped run leaves nothing behind
    except BlockingIOError: return False
    LOCKS.append(f); return not (folder / f'{name}.json').exists()
