"""Extract a catalogue of objects from a decoded Tabletop Simulator save (incl. object JSON embedded as data strings in Lua text).

Lua is never executed: we only regex out `json=[[...]]` literal blocks and parse them as JSON.
Usage: python -I ml/synthetic/tabletop_simulator_extract.py <decoded.json> <out_catalog.json>
"""
import json, re, sys, collections


def walk(o):
    yield o
    for c in o.get('ContainedObjects') or []:
        yield from walk(c)
    for s in (o.get('States') or {}).values():
        yield from walk(s)


def key(o):
    m = o.get('CustomMesh') or {}
    im = o.get('CustomImage') or {}
    cd = o.get('ColorDiffuse') or {}
    return (o.get('Name'), o.get('Nickname', ''), m.get('MeshURL', ''), m.get('DiffuseURL', '') or im.get('ImageURL', ''),
            im.get('ImageSecondaryURL', ''), tuple(round(cd.get(c, 1), 2) for c in 'rgb'))


def main(src, out):
    d = json.load(open(src))
    objs = []
    for t in d['ObjectStates']:
        for o in walk(t):
            objs.append(('save', o))
            for blk in re.findall(r'json=\[\[(.*?)\]\]', o.get('LuaScript', ''), re.S):
                try:
                    j = json.loads(blk)
                except Exception:
                    continue
                for oo in walk(j):
                    objs.append(('lua:' + (o.get('Nickname') or o['Name']), oo))
    groups = collections.OrderedDict()
    for where, o in objs:
        k = key(o)
        g = groups.setdefault(k, {'name': k[0], 'nickname': k[1], 'mesh': k[2], 'diffuse': k[3], 'image2': k[4],
                                  'color': k[5], 'count': 0, 'where': where,
                                  'scale': [o['Transform'].get(a, 1) for a in ('scaleX', 'scaleY', 'scaleZ')] if 'Transform' in o else None,
                                  'custom': o.get('CustomMesh') or o.get('CustomImage')})
        g['count'] += 1
    json.dump(list(groups.values()), open(out, 'w'), indent=1)
    print(len(objs), 'objects,', len(groups), 'distinct')


if __name__ == '__main__':
    main(*sys.argv[1:3])
