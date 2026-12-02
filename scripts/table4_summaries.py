"""Recompute the Table 4 late-training summaries from raw TensorBoard event files.
Dependency-free (raw TFRecord/protobuf parsing). Usage: python table4_summaries.py results/ModEdu results/MiniEdu ...
Uses the last five steps that have both Environment/Cumulative Reward and Environment/Episode Length.
"""
import sys, struct, glob, os, statistics as st
from collections import defaultdict

def varint(b, p):
    r = s = 0
    while True:
        x = b[p]; p += 1
        r |= (x & 0x7F) << s; s += 7
        if not x & 0x80: return r, p

def fields(b):
    p, out = 0, []
    while p < len(b):
        k, p = varint(b, p); f, w = k >> 3, k & 7
        if w == 0: v, p = varint(b, p)
        elif w == 1: v = b[p:p+8]; p += 8
        elif w == 5: v = b[p:p+4]; p += 4
        elif w == 2: n, p = varint(b, p); v = b[p:p+n]; p += n
        else: raise ValueError(w)
        out.append((f, w, v))
    return out

def read_events(path):
    d = open(path, 'rb').read(); p = 0
    while p + 12 <= len(d):
        n = struct.unpack('<Q', d[p:p+8])[0]; p += 12
        ev = d[p:p+n]; p += n + 4
        step = 0; summ = None
        for f, w, v in fields(ev):
            if f == 2: step = v
            if f == 5: summ = v
        if summ is None: continue
        for f, w, v in fields(summ):
            if f != 1: continue
            tag = None; val = None
            for f2, w2, v2 in fields(v):
                if f2 == 1: tag = v2.decode()
                if f2 == 2 and w2 == 5: val = struct.unpack('<f', v2)[0]
            if tag is not None and val is not None:
                yield step, tag, val

def load(run):
    data = defaultdict(dict)
    files = sorted(glob.glob(os.path.join(run, '**', 'events.out.tfevents.*'), recursive=True))
    for fpath in files:
        for step, tag, val in read_events(fpath):
            data[tag][step] = val
    return data, files

R = 'Environment/Cumulative Reward'; L = 'Environment/Episode Length'
for run in sys.argv[1:]:
    data, files = load(run)
    print('=====', os.path.basename(run), 'files:', len(files))
    steps = sorted(set(data[R]) & set(data[L]))
    last = steps[-5:]
    rv = [data[R][s] for s in last]; lv = [data[L][s] for s in last]
    sd = lambda x: st.stdev(x) if len(x) > 1 else float('nan')
    print('  steps', last[0], '-', last[-1], 'n', len(last))
    print('  return %.5f +- %.5f   length %.3f +- %.3f' % (st.mean(rv), sd(rv), st.mean(lv), sd(lv)))
    for s in last: print('    ', s, round(data[R][s], 4), round(data[L][s], 3))
    for s in (8200000,):
        if s in data[L]: print('  @8.2M length', round(data[L][s], 1), 'return', round(data[R].get(s, float('nan')), 3))
    if 'Policy/GAIL Reward' in data or any('GAIL' in t for t in data):
        gt = [t for t in data if 'GAIL' in t]
        for t in sorted(gt):
            ks = sorted(data[t]); print('  ', t, 'first', ks[0], round(data[t][ks[0]], 3), 'last', ks[-1], round(data[t][ks[-1]], 3))
    if len(sys.argv) and os.environ.get('TAGS'): print('  tags', sorted(data))
