"""Generate a synthetic Tabletop Simulator run end to end: Blender renders -> labelled JPEG frames -> stats + contact sheets.

Usage (repo root, after `source ml/env.sh`):
  python ml/synthetic/generate.py <n_frames> [--run data/work/synthetic_simulation/run_YYYY-MM-DD] [--seed 1] [--chunk 100] [--version v1] [--keep-raw] [--min-visible 0.20]
  SYNTHETIC_VIEWS=cycle  -> frames cycle top-down / oblique / close-up (for review pilots); sheet shows all frames if n <= 20
Raw renders go to <run>/raw/ (PNG + id masks + projected hulls; deleted at the end unless --keep-raw), labelled frames to
<run>/images, <run>/labels; sheets: <run>/contact_sheet.jpg (12 frames), <run>/crops_sheet.jpg (box crops per class),
<run>/ignored_sheet.jpg (pieces left without a box, with reasons).
"""
import datetime, os, re, shutil, subprocess, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT)
from ml.classes import ID, LABELLED  # noqa: E402

BLENDER = os.environ.get('BLENDER', 'blender')
ASSETS = f'{ROOT}/data/sources/tabletop_simulator_root/assets'


def check_ids():
    src = open(f'{ROOT}/ml/synthetic/render_blender.py').read()
    ids = dict(re.findall(r"'(\w+)': (\d+)", src[src.index('LABEL_IDS'):src.index('}', src.index('LABEL_IDS'))]))
    for n, i in ids.items():
        assert ID[n] == int(i), (n, i)
    assert sorted(int(i) for i in ids.values()) == sorted(LABELLED)


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def main():
    check_ids()
    n = int(sys.argv[1])
    run = os.path.abspath(arg('--run', f'{ROOT}/data/work/synthetic_simulation/run_{datetime.date.today()}'))
    seed, chunk, version = int(arg('--seed', 1)), int(arg('--chunk', 100)), arg('--version', 'v1')
    raw = f'{run}/raw'
    os.makedirs(raw, exist_ok=True)
    atlas = f'{ROOT}/data/work/synthetic_simulation/die_atlas.png'
    if not os.path.exists(atlas):
        subprocess.run([sys.executable, f'{ROOT}/ml/synthetic/die_atlas.py', atlas], check=True)
    for first in range(0, n, chunk):
        cnt = min(chunk, n - first)
        if all(os.path.exists(f'{raw}/{k:05d}.json') for k in range(first, first + cnt)):
            continue
        log = open(f'{raw}/blender_{first:05d}.log', 'w')
        subprocess.run([BLENDER, '-b', '--factory-startup', '--python', f'{ROOT}/ml/synthetic/render_blender.py', '--',
                        ASSETS, raw, str(first), str(cnt), str(seed), atlas], check=True, stdout=log, stderr=subprocess.STDOUT,
                       cwd='/tmp')
        print(f'rendered {first + cnt}/{n}', flush=True)
    py = sys.executable
    subprocess.run([py, f'{ROOT}/ml/synthetic/post.py', raw, run, '--version', version, '--min-visible', arg('--min-visible', '0.20')],
                   check=True)
    subprocess.run([py, f'{ROOT}/ml/synthetic/sheet.py', run, f'{run}/contact_sheet.jpg', str(min(n, 12) if n > 20 else n)], check=True)
    subprocess.run([py, f'{ROOT}/ml/synthetic/sheet.py', run, f'{run}/crops_sheet.jpg', '--crops'], check=True)
    subprocess.run([py, f'{ROOT}/ml/synthetic/sheet.py', run, f'{run}/ignored_sheet.jpg', '6', '--ignored'], check=True)
    if '--keep-raw' not in sys.argv:
        shutil.rmtree(raw)


if __name__ == '__main__':
    main()
