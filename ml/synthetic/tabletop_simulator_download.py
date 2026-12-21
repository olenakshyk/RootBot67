"""Download the mesh/texture URLs of a catalogue (from tabletop_simulator_extract.py) into an asset dir. Files are data only.

Old cloud-3.steamusercontent.com hosts are rewritten to cdn.steamusercontent.com. Writes <dir>/urls.json (url -> file).
Usage: python -I ml/synthetic/tabletop_simulator_download.py <catalog.json> <asset_dir> [--all-cards]
"""
import hashlib, json, os, sys, urllib.request

SKIP = {'Card', 'Deck', 'DeckCustom', 'CardCustom', 'Custom_PDF'}
MAGIC = [(b'\x89PNG', 'png'), (b'\xff\xd8', 'jpg'), (b'#', 'obj'), (b'v ', 'obj'), (b'o ', 'obj'), (b'mtllib', 'obj'),
         (b'UnityFS', 'unity3d')]


def fix(u):
    for h in ('http://cloud-3.steamusercontent.com', 'https://cloud-3.steamusercontent.com',
              'http://cloud-2.steamusercontent.com', 'https://steamusercontent-a.akamaihd.net'):
        if u.startswith(h):
            return 'https://cdn.steamusercontent.com' + u[len(h):]
    return u


def main(cat, out):
    os.makedirs(out, exist_ok=True)
    idx_path = os.path.join(out, 'urls.json')
    idx = json.load(open(idx_path)) if os.path.exists(idx_path) else {}
    urls = []
    for g in json.load(open(cat)):
        if g['name'] in SKIP:
            continue
        for k in ('mesh', 'diffuse', 'image2'):
            if g[k] and g[k] not in urls:
                urls.append(g[k])
    for u in urls:
        if u in idx:
            continue
        try:
            req = urllib.request.Request(fix(u), headers={'User-Agent': 'Mozilla/5.0'})
            b = urllib.request.urlopen(req, timeout=60).read()
        except Exception as e:
            print('FAIL', u, e); idx[u] = None; continue
        ext = next((e for m, e in MAGIC if b.startswith(m)), 'bin')
        fn = hashlib.sha1(u.encode()).hexdigest()[:12] + '.' + ext
        open(os.path.join(out, fn), 'wb').write(b)
        idx[u] = fn
        print(fn, len(b))
        json.dump(idx, open(idx_path, 'w'), indent=1)
    json.dump(idx, open(idx_path, 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
