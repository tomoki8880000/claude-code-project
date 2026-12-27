"""中山だけで学習 vs 全10場で学習、距離の絞り方を、同じ2026年のレースで比べる。過去の有馬記念でも確かめる。使い方: python3 scripts/reverse_check.py"""
import sys, io, contextlib, itertools, numpy as np
sys.path.insert(0, 'scripts')
with contextlib.redirect_stdout(io.StringIO()): import reverse_search as V
I, T = V.I, V.T; rng = np.random.default_rng(3); SB = [s for s in T.S if s['day'] >= '20240701' and s['k'] in I.PY]
for d, s in zip(V.DB, SB): d['k'] = s['k']
for d, n in zip(V.DA, I.N): d['k'] = n['k']; d['x29'] = None
B = {d['k']: d for d in V.DB}; W = [d for d in V.DA if d['k'] in B]
def fit(ds): X, g, r = V.stk(ds); return I.fit(X, g, len(r))
def ev(ds, b): X, g, r = V.stk(ds); return np.bincount(r, -np.log(np.bincount(g, np.exp(np.clip(X @ b, -30, 30)), len(r))), len(ds))
def cmp(nm, d, day):
    u, i = np.unique(day, return_inverse=True); s, c = np.bincount(i, d), np.bincount(i); z = [(lambda j: s[j].sum() / c[j].sum())(rng.integers(0, len(u), len(u))) for _ in range(1000)]; print(f'{nm}: {d.mean():+.3f} [{np.percentile(z,2.5):+.3f},{np.percentile(z,97.5):+.3f}] ({len(d)}レース)')
ba = fit([d for d in V.DA if d['day'] < '20260101']); bb = fit([d for d in V.DB if d['day'] < '20260101']); bl = fit([d for d in V.DB if d['day'] < '20260101' and d['dist'] >= 2200])
te = [d for d in W if d['day'] >= '20260101']; tb = [B[d['k']] for d in te]; dy = [d['day'] for d in te]; print('同じ中山の2026年のレースで比較(プラスなら前者が良い)')
cmp('全場で学習 − 中山だけ(同じ項目を全部)', ev(tb, bb) - ev(te, ba), dy)
tr = [d for d in I.N if d['day'] < '20260101']; t9 = {d['k']: d for d in I.N}; X, g, dd = I.stack(tr, I.fo); b9 = I.fit(X, g, len(dd)); r9 = np.array([I.seq(t9[d['k']], lambda p: I.fo(t9[d['k']], p) @ b9) for d in te]); rb = np.array([I.seq(t9[d['k']], lambda p: B[d['k']]['x'] @ bb) for d in te]); cmp('全場で学習 − 採用していた29章の方法', rb - r9, dy)
mx = np.array([I.seq(t9[d['k']], lambda p: (B[d['k']]['x'] @ bb + I.fo(t9[d['k']], p) @ b9) / 2) for d in te]); cmp('両方の平均 − 29章の方法', mx - r9, dy); cmp('両方の平均 − 全場で学習', mx - rb, dy)
lg = [d for d in V.DB if d['day'] >= '20260101' and d['dist'] >= 2200]; cmp('2200m以上のレース: 2200m以上だけで学習 − 全距離で学習', ev(lg, bl) - ev(lg, bb), [d['day'] for d in lg])
def tr3(e): Q = V.table(e); return Q, sum(Q.transpose(p) for p in itertools.permutations(range(3)))
print('\n過去の有馬記念(その前日までで学習)')
for k in sorted(k for k in B if k[1] == '06' and B[k]['dist'] == 2500 and int(T.R[k][0]['cls']) == 7):
    d = B[k]; b = fit([x for x in V.DB if x['day'] < k[0]]); Q, U = tr3(d['x'] @ b); i = [int(np.where(d['pl'] == p)[0][0]) for p in (1, 2, 3)]; n = len(d['pl']); u = np.array([U[x] for x in itertools.combinations(range(n), 3)]); t = Q.sum((1, 2)) + Q.sum((0, 2)) + Q.sum((0, 1)); o = list(np.argsort(-t)); print(k, '学習', sum(x['day'] < k[0] for x in V.DB), '1〜3着の計算上の順番', [o.index(x) + 1 for x in i], '組', int((u > U[tuple(i)] * (1 + 1e-9)).sum()) + 1, '位 着順つき', int((Q > Q[tuple(i)]).sum()) + 1, '位')
b = fit(V.DB); Q, U = tr3(V.NB @ b); print('\n2026年: 全場で学習 1着', [(int(h) + 1, round(100 * Q.sum((1, 2))[h])) for h in np.argsort(-Q.sum((1, 2)))[:6]], '2着', [(int(h) + 1, round(100 * Q.sum((0, 2))[h])) for h in np.argsort(-Q.sum((0, 2)))[:6]]); print('組', [('-'.join(str(y + 1) for y in x), round(100 * U[x], 1)) for x in sorted(itertools.combinations(range(16), 3), key=lambda x: -U[x])[:8]])
con = V.NB * b; con -= con.mean(0); [print(h, V.NM[h-1], ' '.join(f'{f}{con[h-1, j]:+.2f}' for j, f in enumerate(V.nB) if abs(con[h-1, j]) >= .05), f'計{con[h-1].sum():+.2f}') for h in (1, 15, 2, 10, 13, 16)]
# 両方の平均で今年を計算(29章の方法は全データで学習, 稍重・8.9)
X, g, dd = I.stack(I.N, I.fo); b9 = I.fit(X, g, len(dd)); N0 = dict(X=V.sA, Xo=V.sA, L=I.L, soft=0.)
def two(e1, e2):
    a, z = np.exp(e1), np.exp(e2); Q = np.zeros((16,) * 3)
    for i in range(16):
        for j in range(16):
            if i != j: Q[i, j] = a[i] / a.sum() * z[j] / (z.sum() - z[i]) * z / (z.sum() - z[i] - z[j]); Q[i, j, [i, j]] = 0
    return Q
for nm, w in (('29章の方法だけ', 0.), ('両方の平均', .5), ('全場だけ', 1.)):
    Q = two(*[w * (V.NB @ b) + (1 - w) * (I.fo(N0, p) @ b9) for p in (1, 2)]); U = sum(Q.transpose(p) for p in itertools.permutations(range(3))); u = np.array([U[x] for x in itertools.combinations(range(16), 3)]); t = Q.sum((1, 2)) + Q.sum((0, 2)) + Q.sum((0, 1)); print(nm, '順番', [int(x) + 1 for x in np.argsort(-t)], '| 1-2-15', int((u > U[0, 1, 14] * (1 + 1e-9)).sum()) + 1, '位 %.2f%%' % (100 * U[0, 1, 14]), '| 1→15→2', int((Q > Q[0, 14, 1]).sum()) + 1, '位 %.2f%%' % (100 * Q[0, 14, 1]))
