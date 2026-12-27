"""手順書のための確認: 全10場の計算(39章), +9項目+湿った馬場の経験(40章), 競馬場だけの計算(29章)との平均 を同じ中山2026年のレースで比べる。使い方: python3 scripts/combine_test.py"""
import sys, io, contextlib, numpy as np
sys.path.insert(0, 'scripts')
with contextlib.redirect_stdout(io.StringIO()): import wet_first as W
h, V, I = W.h, W.V, W.I; rng = np.random.default_rng(6); D = W.D; tr = [d for d in D if d['day'] < '20260101']; te = [d for d in D if d['day'] >= '20260101']
nb = V.DB[0]['x'].shape[1]; c0 = lambda ds: [dict(d, x=d['x'][:, :nb]) for d in ds]; b0, b1 = h.fit(c0(tr)), h.fit(tr)
def cmp(nm, d, day):
    u, i = np.unique(day, return_inverse=True); s, c = np.bincount(i, d), np.bincount(i); z = [(lambda j: s[j].sum() / c[j].sum())(rng.integers(0, len(u), len(u))) for _ in range(1000)]; print(f'{nm}: {d.mean():+.3f} [{np.percentile(z,2.5):+.3f},{np.percentile(z,97.5):+.3f}] ({len(d)}レース)')
cmp('全場 2026年: 40章の項目すべて − 39章の全10場', h.ev(te, b1) - h.ev(c0(te), b0), [d['day'] for d in te])
N = {d['k']: d for d in I.N}; X, g, dd = I.stack([d for d in I.N if d['day'] < '20260101'], I.fo); b9 = I.fit(X, g, len(dd)); T = [d for d in te if d['k'] in N]; dy = [d['day'] for d in T]
S = lambda f: np.array([I.seq(N[d['k']], lambda p: f(d, p)) for d in T]); r9 = S(lambda d, p: I.fo(N[d['k']], p) @ b9); r1 = S(lambda d, p: d['x'] @ b1); r0 = S(lambda d, p: d['x'][:, :nb] @ b0)
m1 = S(lambda d, p: (d['x'] @ b1 + I.fo(N[d['k']], p) @ b9) / 2); m0 = S(lambda d, p: (d['x'][:, :nb] @ b0 + I.fo(N[d['k']], p) @ b9) / 2)
for nm, q in (('中山: 40章の項目すべて − 29章', r1 - r9), ('中山: 平均(29章と40章) − 29章', m1 - r9), ('中山: 平均(29章と40章) − 40章だけ', m1 - r1), ('中山: 平均(29章と40章) − 平均(29章と39章)', m1 - m0)): cmp(nm, q, dy)
