"""稍重〜不良の経験がない馬は、湿った馬場で割り引くべきか（人気は不使用）。使い方: python3 scripts/wet_first.py"""
import sys, io, contextlib, itertools, numpy as np
from collections import defaultdict
sys.path.insert(0, 'scripts')
with contextlib.redirect_stdout(io.StringIO()): import hint_test as h
V, T, I = h.V, h.T, h.I; a = list(range(len(h.FN))); P = defaultdict(list)
def w(hs):
    p = P[hs]; s = [x for x in p if x[0]]; m = np.mean([x[1] for x in p]) if p else 0
    return [float(len(p) >= 3 and not s), sum(x[1] - m for x in s) / (len(s) + 2)]   # 3走以上あり湿った馬場は未経験 / 湿った馬場での成績(自分の平均との差)
W = {}; G = {}
for k in T.keys:
    v = T.R[k]; i = T.info[k]; g = v[0]['going'] != '良'; G[k] = g; W[k] = np.array([w(r['horse']) for r in v]); [P[r['horse']].append((g, T.g * i['cls'] - i['m'][j])) for j, r in enumerate(v)]
D = [dict(d, w=W[k], g=G[k], x=np.c_[d['x'], d['z'], W[k] * G[k]], k=k) for d, k in zip(h.D, sorted(h.X0))]; WN = np.array([w(V.NM[j-1]) for j in range(1, 17)]); print({j: (int(WN[j-1, 0]), round(WN[j-1, 1], 2), sum(x[0] for x in P[V.NM[j-1]])) for j in range(1, 17)}, '= (未経験, 湿での成績差, 湿の走数) 1800m以上・2024年以降')
b = h.fit(D); wet = [d for d in D if d['g']]; X, g, r = V.stk(wet); dy = np.array([wet[q]['day'] for q in r]); u, inv = np.unique(dy, return_inverse=True); nb = X.shape[1]
off = X[:, :nb-2] @ b[:nb-2]; est = lambda c: I.fit(X[:, nb-2:], g, len(r), c, off); B = np.array([est(np.bincount(h.rng.integers(0, len(u), len(u)), minlength=len(u))[inv].astype(float)) for _ in range(300)]); e = est(None)
print(f'湿った馬場 {len(wet)}レース: 未経験 {e[0]:+.2f} [{np.percentile(B[:,0],2.5):+.2f},{np.percentile(B[:,0],97.5):+.2f}] / 湿での成績 {e[1]:+.2f} [{np.percentile(B[:,1],2.5):+.2f},{np.percentile(B[:,1],97.5):+.2f}]')
tr = [d for d in D if d['day'] < '20260101']; te = [d for d in D if d['day'] >= '20260101' and d['g']]; cut = lambda ds: [dict(d, x=d['x'][:, :-2]) for d in ds]; q = h.ev(te, h.fit(tr)) - h.ev(cut(te), h.fit(cut(tr))); print(f'2026年の湿った馬場 {len(te)}レース 足した効果 {q.mean():+.4f} (標準誤差 {q.std()/len(q)**.5:.4f})')
cl = [d for d in wet if T.info[d['k']]['cls'] >= 5]
for nm, ds in (('全部', wet), ('重賞・オープン', cl)): f = np.concatenate([d['w'][:, 0] for d in ds]) == 1; y = np.concatenate([d['pl'] <= 3 for d in ds]); p = np.concatenate([(lambda Q: Q.sum((1, 2)) + Q.sum((0, 2)) + Q.sum((0, 1)))(V.table(d['x'][:, :-2] @ b[:-2])) for d in ds]); print(f'  {nm} 未経験 {f.sum()}頭 予測 {p[f].mean():.1%} 実際 {y[f].mean():.1%} / うち予測30%以上 {(f&(p>=.3)).sum()}頭 予測 {p[f&(p>=.3)].mean():.1%} 実際 {y[f&(p>=.3)].mean():.1%}')
Q = V.table(np.c_[V.NB, h.ZN, WN] @ b); U = sum(Q.transpose(p) for p in itertools.permutations(range(3))); print('今年', [('-'.join(str(y + 1) for y in x), round(100 * float(U[x]), 1)) for x in sorted(itertools.combinations(range(16), 3), key=lambda x: -U[x])[:5]], '1→15→2', int((Q > Q[0, 14, 1]).sum()) + 1, '位')
