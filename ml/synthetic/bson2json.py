"""Convert a Tabletop Simulator workshop save (BSON) to JSON. Minimal pure-python BSON reader, no execution of anything.

Usage: python -I ml/synthetic/bson2json.py <in.bson> <out.json>
"""
import json, struct, sys


def _cstr(b, i):
    j = b.index(b'\x00', i)
    return b[i:j].decode('utf-8', 'replace'), j + 1


def _doc(b, i, arr=False):
    n = struct.unpack_from('<i', b, i)[0]
    end = i + n - 1
    i += 4
    out = {}
    while i < end:
        t = b[i]; i += 1
        k, i = _cstr(b, i)
        if t == 1: v = struct.unpack_from('<d', b, i)[0]; i += 8
        elif t == 2:
            l = struct.unpack_from('<i', b, i)[0]; v = b[i + 4:i + 4 + l - 1].decode('utf-8', 'replace'); i += 4 + l
        elif t in (3, 4): v, i = _doc(b, i, t == 4)
        elif t == 5:
            l = struct.unpack_from('<i', b, i)[0]; v = None; i += 5 + l
        elif t == 8: v = bool(b[i]); i += 1
        elif t == 10: v = None
        elif t == 16: v = struct.unpack_from('<i', b, i)[0]; i += 4
        elif t in (17, 18, 9): v = struct.unpack_from('<q', b, i)[0]; i += 8
        elif t == 7: v = b[i:i + 12].hex(); i += 12
        else: raise ValueError(f'bson type {t} at {i}')
        out[k] = v
    if arr:
        out = [out[k] for k in sorted(out, key=int)]
    return out, end + 1


if __name__ == '__main__':
    data = open(sys.argv[1], 'rb').read()
    d, _ = _doc(data, 0)
    json.dump(d, open(sys.argv[2], 'w'), indent=1)
