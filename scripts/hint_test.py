"""的中した人たちの考え方(39章まで使っていなかった材料)を、過去のレースで確かめる（人気は不使用）。使い方: python3 scripts/hint_test.py
 全10場の芝1800m以上。〜2025年で学習し2026年で検証。1段の成績 = γ×クラス − 勝ち馬との差(2000m換算,上限3)
"""
import sys, io, contextlib, itertools, numpy as np
from collections import defaultdict
sys.path.insert(0, 'scripts')
with contextlib.redirect_stdout(io.StringIO()): import reverse_search as V
I, T = V.I, V.T; rng = np.random.default_rng(8); RT = {'05', '04', '07'}   # 左回り: 東京 新潟 中京
SB = [s for s in T.S if s['day'] >= '20240701' and s['k'] in I.PY]; X0 = {s['k']: d for d, s in zip(V.DB, SB)}
FN = ['近4走で一番良い成績', '前走の成績', '前走の上がり順位(速いほど大)', '前走GⅠで3着以内', '前走3000m以上で3着以内', '同じ回りでの成績', '同じ競馬場での3着内率', '同じ騎手での3着内率', '成績の伸び(前走−それ以前)']
H = defaultdict(list)
def feat(h, k, jo, D):
    p = H[h]
    if not p: return [0, 0, 0, 0, 0, 0, 0, 0, 0]
    q = p[-4:]; pf = [x['pf'] for x in q]; l = p[-1]; al = [x['pf'] for x in p]; m = np.mean(al); same = [x['pf'] - m for x in p if (x['v'] in RT) == (k[1] in RT)]; v = [x['t3'] for x in p if x['v'] == k[1]]; j = [x['t3'] for x in p if x['j'] == jo]
    return [max(pf), pf[-1], l['ag'], float(l['cls'] == 7 and l['t3']), float(l['D'] >= 3000 and l['t3']), sum(same) / (len(same) + 2), (sum(v) + .44) / (len(v) + 2) - .22, (sum(j) + .44) / (len(j) + 2) - .22, pf[-1] - (np.mean(pf[:-1]) if len(pf) > 1 else pf[-1])]
Z = {}
for k in T.keys:
    v = T.R[k]; i = T.info[k]; Z[k] = np.array([feat(r['horse'], k, r['jockey'], i['D']) for r in v]); f3 = np.nan_to_num(i['f3'], nan=99); rk = np.argsort(np.argsort(f3))
    for j, r in enumerate(v): H[r['horse']].append(dict(pf=T.g * i['cls'] - i['m'][j], v=k[1], j=r['jockey'], D=i['D'], cls=i['cls'], t3=float(i['pl'][j] <= 3), ag=.5 - rk[j] / max(i['n'] - 1, 1)))
D = [dict(X0[k], z=Z[k]) for k in sorted(X0)]; tr = [d for d in D if d['day'] < '20260101']; te = [d for d in D if d['day'] >= '20260101']
ZN = np.array([feat(V.NM[h-1], ('20261227', '06', 11), V.jn[h].replace(' ', V.JS), 2500) for h in range(1, 17)]); print('いまの値'); [print(h, V.NM[h-1], dict(zip(FN, ZN[h-1].round(2).tolist()))) for h in (1, 15, 2, 10, 13)]
def run(cols, ds): return [dict(day=d['day'], pl=d['pl'], x=np.c_[d['x'], d['z'][:, cols]]) for d in ds]
def ev(ds, b): X, g, r = V.stk(ds); return np.bincount(r, -np.log(np.bincount(g, np.exp(np.clip(X @ b, -30, 30)), len(r))), len(ds))
def fit(ds): X, g, r = V.stk(ds); return I.fit(X, g, len(r))
dy = np.array([d['day'] for d in te]); u, inv = np.unique(dy, return_inverse=True)
def ci(d): s, c = np.bincount(inv, d), np.bincount(inv); b = [(lambda j: s[j].sum() / c[j].sum())(rng.integers(0, len(u), len(u))) for _ in range(600)]; return f'{d.mean():+.4f} [{np.percentile(b,2.5):+.4f},{np.percentile(b,97.5):+.4f}]'
def arima(cols):
    b = fit(run(cols, D)); Q = V.table(np.c_[V.NB, ZN[:, cols]] @ b); U = sum(Q.transpose(p) for p in itertools.permutations(range(3))); w = np.array([U[x] for x in itertools.combinations(range(16), 3)]); t = Q.sum((1, 2)) + Q.sum((0, 2)) + Q.sum((0, 1)); return f"組 {int((w > U[0,1,14]*(1+1e-9)).sum())+1}位 {100*U[0,1,14]:.1f}% 着順つき {int((Q > Q[0,14,1]).sum())+1}位 上位 {[int(x)+1 for x in np.argsort(-t)[:7]]}", b
base = ev(run([], te), fit(run([], tr))); print(f'\n学習{len(tr)} 検証{len(te)}レース / 足す前: {arima([])[0]}'); keep = []; big = np.array([T.info[k]['cls'] >= 5 for k in sorted(X0) if k[0] >= '20260101'])
for c, n in enumerate(FN): d = ev(run([c], te), fit(run([c], tr))) - base; s, b = arima([c]); print(f'{n}: 効き方 {b[-1]:+.2f} / 2026年 {ci(d)} 重賞{big.sum()}レース {d[big].mean():+.4f}(±{d[big].std()/big.sum()**.5:.4f}) | {s}')
a = list(range(len(FN))); d = ev(run(a, te), fit(run(a, tr))) - base; print(f'全部: {ci(d)} 重賞 {d[big].mean():+.4f}(±{d[big].std()/big.sum()**.5:.4f}) | {arima(a)[0]}')
def show(cols, w=None):
    b = fit(run(cols, D)); Q = V.table(np.c_[V.NB, ZN[:, cols]] @ b); U = sum(Q.transpose(p) for p in itertools.permutations(range(3))); print('組の上位', [('-'.join(str(y + 1) for y in x), round(100 * float(U[x]), 1)) for x in sorted(itertools.combinations(range(16), 3), key=lambda x: -U[x])[:6]]); o = [np.unravel_index(q, Q.shape) for q in np.argsort(-Q.ravel())[:20]]; print('着順つき上位', [('-'.join(str(int(y) + 1) for y in x), round(100 * float(Q[x]), 2)) for x in o]); t = Q.sum((1, 2)) + Q.sum((0, 2)) + Q.sum((0, 1)); print('3着内率', {int(i) + 1: f'{t[i]:.0%}' for i in np.argsort(-t)})
    N = np.c_[V.NB, ZN[:, cols]] * b; N -= N.mean(0); nm = V.nB + [FN[c] for c in cols]; [print(h, V.NM[h-1], ' '.join(f'{nm[j]}{N[h-1, j]:+.2f}' for j in range(len(nm)) if abs(N[h-1, j]) >= .08), f'計{N[h-1].sum():+.2f}') for h in (1, 15, 2, 10, 13, 16)]
show(a)
print('\n1つずつ抜く(2026年の成績の低下)'); fu = ev(run(a, te), fit(run(a, tr))); [print('  ', FN[c], ci(fu - ev(run([x for x in a if x != c], te), fit(run([x for x in a if x != c], tr))))) for c in a]
print('\n過去の有馬記念(前日までで学習)')
for d, k in zip(D, sorted(X0)):
    if k[1] == '06' and d['dist'] == 2500 and T.info[k]['cls'] == 7:
        for nm, c in (('足す前', []), ('全部', a)):
            b = fit(run(c, [x for x in D if x['day'] < d['day']])); Q = V.table(np.c_[d['x'], d['z'][:, c]] @ b); U = sum(Q.transpose(p) for p in itertools.permutations(range(3))); i = tuple(int(np.where(d['pl'] == p)[0][0]) for p in (1, 2, 3)); w = np.array([U[x] for x in itertools.combinations(range(len(d['pl'])), 3)]); print(k[0], nm, '組', int((w > U[i] * (1 + 1e-9)).sum()) + 1, '位')
print('\n2026年 14頭以上のレース')
for nm, c in (('足す前', []), ('全部', a)):
    b = fit(run(c, tr)); tk, n5 = [], []
    for d in te:
        i = [np.where(d['pl'] == p)[0] for p in (1, 2, 3)]
        if any(len(x) != 1 for x in i) or len(d['pl']) < 14: continue
        i = tuple(int(x[0]) for x in i); Q = V.table(np.c_[d['x'], d['z'][:, c]] @ b); U = sum(Q.transpose(p) for p in itertools.permutations(range(3))); w = np.array([U[x] for x in itertools.combinations(range(len(d['pl'])), 3)]); tk.append(int((w > U[i] * (1 + 1e-9)).sum()) + 1); t = Q.sum((1, 2)) + Q.sum((0, 2)) + Q.sum((0, 1)); n5.append(set(i) <= set(np.argsort(-t)[:5].tolist()))
    tk = np.array(tk); print(nm, len(tk), f'組1位 {np.mean(tk==1):.1%} 2位以内 {np.mean(tk<=2):.1%} 10位以内 {np.mean(tk<=10):.1%} 上位5頭で決着 {np.mean(n5):.1%}')
