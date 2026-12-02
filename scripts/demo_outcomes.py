"""Recount terminal outcomes and per-episode environmental return in an ML-Agents .demo file.
Dependency-free (raw protobuf parsing). Usage: python demo_outcomes.py demonstrations/butondemo.demo
"""
import sys, struct, statistics as st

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
        elif w == 5: v = struct.unpack('<f', b[p:p+4])[0]; p += 4
        elif w == 2: n, p = varint(b, p); v = b[p:p+n]; p += n
        else: raise ValueError(w)
        out.append((f, w, v))
    return out

data = open(sys.argv[1], 'rb').read()
n, p = varint(data, 0)
meta = fields(data[p:p+n])
print('META', [(f, v if not isinstance(v, bytes) else v[:40]) for f, w, v in meta])
p = 33
n, p = varint(data, p); p += n  # brain params
recs = []
# ML-Agents' demo loader stops at number_steps from the metadata (field 3)
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else next(v for f, w, v in meta if f == 3)
while p < len(data) and len(recs) < LIMIT:
    n, p0 = varint(data, p); msg = data[p0:p0+n]
    try: fields(msg)
    except Exception: print('trailing bytes at', p, len(data)-p); break
    p = p0 + n
    ai = next((v for f, w, v in fields(msg) if f == 1), b'')
    fs = fields(ai)
    rew = sum(v for f, w, v in fs if f == 7)
    done = any(f == 8 and v for f, w, v in fs)
    maxs = any(f == 9 and v for f, w, v in fs)
    recs.append((rew, done, maxs))
print('records', len(recs), 'terminal flags', sum(d for _, d, _ in recs), 'max_step', sum(m for *_, m in recs))
eps, cur = [], []
for r in recs:
    cur.append(r)
    if r[1]: eps.append(cur); cur = []
print('completed episodes', len(eps), 'trailing records without done', len(cur))
term = [e[-1][0] for e in eps]
goals = sum(t > 0 for t in term); walls = sum(t < 0 for t in term)
print('terminal reward >0 (goal):', goals, ' <0 (wall):', walls, ' ==0:', sum(t == 0 for t in term))
print('distinct terminal rewards', sorted(set(round(t, 4) for t in term)))
tot = [sum(x[0] for x in e) for e in eps]
print('episode return mean %.4f sd %.4f' % (st.mean(tot), st.stdev(tot)))
print('trailing segment reward sum %.4f' % sum(x[0] for x in cur))
print('lengths', [len(e) for e in eps][:60])
