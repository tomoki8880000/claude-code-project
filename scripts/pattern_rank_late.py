"""③最後の伸びを組み込んで、パターンA〜Dごとに、各馬の1着・2着・3着の割合をモデルで計算する（人気は不使用）。
使い方: python3 scripts/pattern_rank_late.py  → data/pattern_probs_late.csv, data/pattern_combos_late.csv
 ③ = JRA全場の芝1800m以上・近4走の(4コーナー順位−着順)/(頭数−1)の平均(28章)。パターンごとの効き方も推定する
 A=稍重〜重・クッション値8.5以下 / C=良 : 1着と2・3着で「前で回る力」の効き方を分けて推定
 B=前残り(1〜3着のうち2頭以上が最初の角3番手以内だったレース) / D=前崩れ(同0頭) : そのレースだけの「前で回る力」の効き方を推定。馬場は稍重・8.6以上と置く
 騎手: skill=同じ馬どうしの効果(ほぼ0), signal=推定値のまま(馬の強さの手がかり)
"""
import sys, io, csv, contextlib, itertools, numpy as np
sys.path.insert(0, 'scripts'); sys.argv = ['x', '1800']
with contextlib.redirect_stdout(io.StringIO()):
    import all_weights as A, final_rank as FR
    sys.argv = ['x', 'data/jra_turf_1800plus_2024_2026.csv']; import stamina as T
iS, iF, iJ, iZ = (A.F.index(x) for x in ('前', '前×軟', '騎手', '騎手枠')); K = len(A.F); bj = FR.b2[0]
kind = {}
for k in A.R:
    t = [r for r in A.R[k] if r['place'].isdigit() and r['corner'] and int(r['place']) <= 3]; c = sum(int(r['corner'].split('-')[0]) <= 3 for r in t)
    kind[k] = 'B' if c >= 2 else 'D' if c == 0 else 'M'
TS = {x['k']: x for x in T.S}
for k, d in zip(sorted(A.R), A.D):
    d['kind'] = kind[k]; k2 = (k[0], '06', k[1]); d['L'] = None
    if k2 in TS:
        m = {r['horse']: x[5:6].tolist() + [x[2]] for r, x in zip(T.R[k2], TS[k2]['X'])}
        d['L'] = np.array([m[r['horse']] for r in A.R[k] if r['place'].isdigit() and r['corner'] and r['time']])
n0 = len(A.ds); A.ds = [d for d in A.ds if d['L'] is not None]; print('③を付けられたレース', len(A.ds), '/', n0)
NOWL = np.array([[np.mean([x[5] for x in T.P[A.NAME[h]][-4:]]), 0] for h in range(1, 17)])
print('レース数', {x: sum(d['kind'] == x for d in A.ds) for x in 'BMD'}, '軟', {x: sum(d['kind'] == x and d['X'][:, iF].any() for d in A.ds) for x in 'BMD'})
def ext(X, stage, kd, mode, L):
    s, sf = X[:, iS], X[:, iF]; w = float(stage == 1)
    c = L[:, 0]; soft = float(sf.any())
    return np.c_[X, s * w, sf * w, L, c * soft] if mode == 'AC' else np.c_[X, s * (kd == 'B'), s * (kd == 'D'), L, c * (kd == 'B'), c * (kd == 'D')]
def prep(mode, ds=None):
    X, g, day, i = [], [], [], 0
    for d in (ds or A.ds):
        for p in (1, 2, 3):
            keep = d['pl'] >= p; win = np.where(d['pl'][keep] == p)[0]
            if len(win) != 1: continue
            x = ext(d['X'][keep], p, d['kind'], mode, d['L'][keep]); X.append(x - x[win[0]]); g += [i] * len(x); day.append(d['day']); i += 1
    return np.vstack(X), np.array(g), np.array(day)
days = np.array(sorted({d['day'] for d in A.ds})); SD0 = A.SD.copy()
def fit(P, g, n, wt=None): A.SD = np.maximum(P.std(0), 1e-6); return A.fit(P, g, n, wt)
def sc(b, sig):
    b = b.copy()
    if not sig: b[iJ] = b[0] * bj; b[iZ] = 0
    return b
M = {}
for mode in ('AC', 'BD'):
    P, g, day = prep(mode); n = len(day); di = np.searchsorted(days, day); r = np.random.default_rng(3)
    b = fit(P, g, n); B = np.array([fit(P, g, n, np.bincount(r.integers(0, len(days), len(days)), minlength=len(days))[di].astype(float)) for _ in range(300)]); M[mode] = (b, B)
    f = lambda j: '%+.2f [%+.2f,%+.2f]' % (sum(b[i] for i in j), *np.percentile(B[:, j].sum(1), [2.5, 97.5]))
    if mode == 'AC': print('前の効き方 良・1着', f([iS, K]), '| 良・2-3着', f([iS]), '| 軟・1着', f([iS, iF, K, K + 1]), '| 軟・2-3着', f([iS, iF]))
    else: print('前の効き方 前残りB', f([iS, K]), '| 中間', f([iS]), '| 前崩れD', f([iS, K + 1]))
    if mode == 'AC': print('③の効き方 良', f([K + 2]), '| 軟', f([K + 2, K + 4]))
    else: print('③の効き方 前残りB', f([K + 2, K + 4]), '| 中間', f([K + 2]), '| 前崩れD', f([K + 2, K + 5]))
    tr = [d for d in A.ds if d['day'] < '20260101']; te = [d for d in A.ds if d['day'] >= '20260101']; X1, g1, d1 = prep(mode, tr); X2, g2, d2 = prep(mode, te)
    LLf = lambda c: -np.log(np.bincount(g2, np.exp(X2[:, c] @ fit(X1[:, c], g1, len(d1))), len(d2))); al = list(range(X1.shape[1])); q = LLf(al) - LLf(al[:K + 2]); print(f'  2026年 ③ありとなしの差 {q.mean():+.4f} (標準誤差 {q.std()/len(q)**.5:.4f})')
def probs(pat, b):
    mode, so, we = {'A': ('AC', 1, 1), 'B': ('BD', 0, 1), 'C': ('AC', 0, 0), 'D': ('BD', 0, 1)}[pat]; N = A.now(so, we)
    e1 = np.exp(ext(N, 1, pat, mode, NOWL) @ b); e2 = np.exp(ext(N, 2, pat, mode, NOWL) @ b); T = np.zeros((16, 16, 16))
    p1 = e1 / e1.sum()
    for i in range(16):
        q = e2.copy(); q[i] = 0; q /= q.sum()
        for j in range(16):
            if j == i: continue
            z = e2.copy(); z[[i, j]] = 0; T[i, j] = p1[i] * q[j] * z / z.sum()
    return T
w1 = csv.writer(open('data/pattern_probs_late.csv', 'w', newline='', encoding='utf-8')); w1.writerow(['pattern', 'jockey', 'num', 'horse', 'p1', 'p2', 'p3', 'top3'])
w2 = csv.writer(open('data/pattern_combos_late.csv', 'w', newline='', encoding='utf-8')); w2.writerow(['pattern', 'jockey', 'first', 'second', 'third', 'prob'])
for pat in 'ABCD':
    print('\n==', pat); L = {}
    for sig in (0, 1):
        T = probs(pat, sc(M['BD' if pat in 'BD' else 'AC'][0], sig)); pr = [T.sum((1, 2)), T.sum((0, 2)), T.sum((0, 1))]; nm = ('skill', 'signal')[sig]
        for h in range(16): w1.writerow([pat, nm, h + 1, A.NAME[h + 1]] + [round(float(p[h]), 4) for p in pr] + [round(float(sum(p[h] for p in pr)), 4)])
        ix = np.argsort(-T.ravel())[:3360]
        for q in ix: i, j, k = np.unravel_index(q, T.shape); w2.writerow([pat, nm, i + 1, j + 1, k + 1, round(float(T[i, j, k]), 6)])
        for c, p in enumerate(pr): L[sig, c] = [h + 1 for h in np.argsort(-p) if p[h] >= 1 / 16]; print(nm, f'{c+1}着', ' '.join(f'{h+1}({100*p[h]:.0f})' for h in np.argsort(-p)))
        print('  組', ' '.join('%d-%d-%d(%.1f)' % (*[x + 1 for x in np.unravel_index(q, T.shape)], 100 * T.ravel()[q]) for q in ix[:6]))
    for c in range(3): print(f'  {c+1}着 両方 {[h for h in L[0,c] if h in L[1,c]]} 腕だけ {[h for h in L[0,c] if h not in L[1,c]]} 手がかり {[h for h in L[1,c] if h not in L[0,c]]}')
