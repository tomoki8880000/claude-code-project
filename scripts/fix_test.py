"""37章の改善点の検証（人気は不使用）。直し方は2025年までで選び、2026年で確かめる。使い方: python3 scripts/fix_test.py"""
import sys, io, csv, contextlib, numpy as np
from collections import defaultdict
sys.path.insert(0, 'scripts')
with contextlib.redirect_stdout(io.StringIO()):
    sys.argv = ['x', 'data/jra_turf_1800plus_2024_2026.csv']; import stamina as T
    sys.argv = ['x', '100']; import pace_model as M
rng = np.random.default_rng(9); PY = {s['k']: s for s in M.S}
def fit(X, g, n, off=0., lam=1.):
    sd = X.std(0) + 1e-9; Z = X / sd; b = np.zeros(Z.shape[1])
    for _ in range(40):
        e = np.exp(np.clip(Z @ b + off, -30, 30)); p = e / np.bincount(g, e, n)[g]; m = np.stack([np.bincount(g, p * Z[:, j], n) for j in range(Z.shape[1])], 1)
        st = np.linalg.solve((Z * p[:, None]).T @ Z - m.T @ m + lam * np.eye(len(b)), Z.T @ p + lam * b); b -= st
        if abs(st).max() < 1e-7: break
    return b / sd
def stack(ds, key):
    X, g, r, i = [], [], [], 0
    for q, d in enumerate(ds):
        for p in (1, 2, 3):
            kp = d['pl'] >= p; w = np.where(d['pl'][kp] == p)[0]
            if len(w) != 1 or kp.sum() < 2: continue
            x = d[key][kp]; X.append(x - x[w[0]]); g += [i] * int(kp.sum()); r.append(q); i += 1
    return np.vstack(X), np.array(g), np.array(r)
def lls(ds, key, b):   # 1レースごとの対数尤度
    X, g, r = stack(ds, key); return np.bincount(r, -np.log(np.bincount(g, np.exp(np.clip(X @ b, -30, 30)), len(r))), len(ds))
def tr(ds, key): X, g, r = stack(ds, key); return fit(X, g, len(r))
def cmp(nm, a, b, ds):
    d = a - b; day = np.array([x['day'] for x in ds]); u, inv = np.unique(day, return_inverse=True); sm, ct = np.bincount(inv, d), np.bincount(inv); B = [(lambda i: sm[i].sum() / ct[i].sum())(rng.integers(0, len(u), len(u))) for _ in range(1000)]; print(f'   {nm}: {d.mean():+.4f} [{np.percentile(B,2.5):+.4f},{np.percentile(B,97.5):+.4f}] ({len(d)}レース)')
# --- 1. 騎手 ---
J = defaultdict(list); iJ = 7; import datetime as dt; o = lambda s: dt.date(int(s[:4]), int(s[4:6]), int(s[6:])).toordinal()
D = []
for s in T.S:   # 騎手の3着内率を「全期間」「直近1年」×縮め方で作り直す(そのレースより前だけ)
    v = T.R[s['k']]; t0 = o(s['day']); al, yr = [], []
    for r in v: h = J[r['jockey']]; al.append((sum(x[1] for x in h), len(h))); q = [x[1] for x in h if t0 - x[0] <= 365]; yr.append((sum(q), len(q)))
    d = dict(day=s['day'], k=s['k'], pl=s['pl'], f=T.final(s['X'])); d['J'] = {('全期間' if w == 0 else '直近1年', k): np.array([(t + .22 * k) / (n + k) - .22 for t, n in (al if w == 0 else yr)]) for w in (0, 1) for k in (40, 100, 200)}; D.append(d)
    for r, p in zip(v, s['pl']): J[r['jockey']].append((t0, float(p <= 3)))
D = [d for d in D if d['day'] >= '20240701' and d['k'] in PY]; A1 = [d for d in D if d['day'] < '20250701']; A2 = [d for d in D if '20250701' <= d['day'] < '20260101']; TR = A1 + A2; TE = [d for d in D if d['day'] >= '20260101']
best = None; print('1. 騎手の点(2025年前半までで重みを決め、2025年後半で選ぶ)')
for kk in D[0]['J']:
    for d in D: x = d['f'].copy(); x[:, iJ] = d['J'][kk]; d['x'] = x
    b = tr(A1, 'x')
    for m in (0, .25, .5, .75, 1.): c = b.copy(); c[iJ] *= m; v = lls(A2, 'x', c).mean(); best = max(best or (-9e9,), (v, kk, m))
    print('  ', kk, ' '.join(f'×{m}:{lls(A2, "x", np.where(np.arange(len(b)) == iJ, b * m, b)).mean():.4f}' for m in (0, .25, .5, .75, 1.)))
print('   選ばれた形', best[1:], ); kk, m = best[1:]
def calib(ds, key, b, nm):
    P, Y, Jv, dy = [], [], [], []
    for d in ds:
        e = np.exp(d[key] @ b); n = len(e); p1 = e / e.sum(); t = p1.copy(); S = e.sum(); q = e[None] / (S - e[:, None]); np.fill_diagonal(q, 0); t += p1 @ q; pij = p1[:, None] * q; den = S - e[:, None] - e[None]; np.fill_diagonal(den, 1); w = pij / den; tot = w.sum(); t += e * (tot - w.sum(0) - w.sum(1)); P += list(t); Y += list(d['pl'] <= 3); Jv += list(d[key][:, iJ]); dy += [d['day']] * n
    P, Y, Jv, dy = map(np.array, (P, Y, Jv, dy)); u, inv = np.unique(dy, return_inverse=True); h = Jv >= np.percentile(Jv, 90); r = (Y - P) * h; a, c = np.bincount(inv, r), np.bincount(inv, h); B = [100 * a[i].sum() / c[i].sum() for i in (rng.integers(0, len(u), len(u)) for _ in range(500))]; print(f'   {nm} 騎手の点が上位1割 {h.sum()}頭: 予測 {P[h].mean():.0%} 実際 {Y[h].mean():.0%} 差 {100*(Y[h].mean()-P[h].mean()):+.1f} [{np.percentile(B,2.5):+.1f},{np.percentile(B,97.5):+.1f}]')
b0 = tr(TR, 'f')
for d in D: x = d['f'].copy(); x[:, iJ] = d['J'][kk]; d['x'] = x
b1 = tr(TR, 'x'); b1[iJ] *= m
for nm, ds in (('ほかの9場 2026年', [d for d in TE if d['k'][1] != '06']), ('中山 2026年', [d for d in TE if d['k'][1] == '06'])):
    cmp(nm + ' 直した形−元', lls(ds, 'x', b1), lls(ds, 'f', b0), ds); calib(ds, 'f', b0, '元の形  '); calib(ds, 'x', b1, '直した形')
# --- 2. ペースの基準: 同じ重賞の過去のペースは翌年に続くか ---
NMR = {(r['date'], r['venue'], int(r['race_no'])): r['race_name'].split('（')[0].strip() for r in csv.DictReader(open('data/jra_turf_race_names_2024_2026.csv', encoding='utf-8'))}
a0 = M.fitP(M.U, M.fitL(M.U)); bL = M.fitL(M.U); E = defaultdict(list)
for s in M.S:
    k = s['k']; c = int(M.R[k][0]['cls'])
    if c >= 5: E[NMR.get(k), k[1], s['D']].append((k[0], s['y'] - np.dot(M.rf(s, bL), a0), s['D'], c))
def pers(f, nm):
    P = [(v[i][1], v[j][1]) for v in E.values() if f(v[0]) for i in range(len(v)) for j in range(i + 1, len(v)) if v[i][0][:4] != v[j][0][:4]]; G = [v for v in E.values() if f(v[0]) and len(v) > 1]; x = np.array(P); sb = np.mean(x[:, 0] * x[:, 1]) - x.mean() ** 2; sw = np.mean((x[:, 0] - x[:, 1]) ** 2) / 2
    B = []
    for _ in range(500): g = [G[i] for i in rng.integers(0, len(G), len(G))]; z = np.array([(v[i][1], v[j][1]) for v in g for i in range(len(v)) for j in range(i + 1, len(v)) if v[i][0][:4] != v[j][0][:4]]); B.append(np.mean(z[:, 0] * z[:, 1]) - z.mean() ** 2)
    sb0 = max(sb, 0); print(f'   {nm}: {len(G)}競走 {len(P)}組 レース固有の分散 {sb:+.2f} [{np.percentile(B,2.5):+.2f},{np.percentile(B,97.5):+.2f}] 年ごとの分散 {sw:.2f} → 過去n年の平均に置く重み n=2: {2*sb0/(2*sb0+sw):.0%} n=10: {10*sb0/(10*sb0+sw):.0%}'); return 10 * sb0 / (10 * sb0 + sw)
print('2. ペースの基準(同じ重賞の前年までの「予想とのずれ」が続くか)'); wt = pers(lambda v: True, '重賞すべて'); pers(lambda v: v[2] >= 2200, '重賞2200m以上')
# --- 3. 先頭候補ごとのペース ---
print('3. 先頭候補のペース(2026年で確認)'); PH = defaultdict(list); K3 = (0.5, 1, 2, 5)
for s in M.S:
    v = M.R[s['k']]; h1 = [[x for x in PH[r['horse']]] for r in v]; s['h'] = {}
    for k in K3:
        s['h']['先頭', k] = np.array([sum(y for c, y in p if c == 1) / (sum(c == 1 for c, y in p) + k) for p in h1]); s['h']['3番手内', k] = np.array([sum(y for c, y in p if c <= 3) / (sum(c <= 3 for c, y in p) + k) for p in h1])
    for r in v: PH[r['horse']].append((int(r['corner'].split('-')[0]), s['y']))
U1 = [s for s in M.U if s['k'][0] < '20250701']; U2 = [s for s in M.U if '20250701' <= s['k'][0] < '20260101']; UT = [s for s in M.U if s['k'][0] >= '20260101']
def Z(s, b, spec):
    base = M.rf(s, b); base = [x for i, x in enumerate(base) if i != 4]; p = M.pl(s['X'], b)
    if spec is None: return base + [p @ s['hab']]
    kd, k, how = spec; h = s['h'][kd, k]; top = np.argsort(-p); return base + ([p @ h] if how == '平均' else [h[top[0]]] if how == '1番手' else [p @ h, h[top[0]], h[top[1]]])
def fp(ds, b, sp): X = np.array([Z(s, b, sp) for s in ds]); return np.linalg.solve(X.T @ X + np.diag([0.] + [1.] * (X.shape[1] - 1)), X.T @ np.array([s['y'] for s in ds]))
er = lambda ds, b, a, sp: np.array([s['y'] for s in ds]) - np.array([Z(s, b, sp) for s in ds]) @ a
bb = M.fitL(U1); sp = [None] + [(kd, k, h) for kd in ('先頭', '3番手内') for k in K3 for h in ('平均', '1番手', '両方')]; sc = [(np.mean(er(U2, bb, fp(U1, bb, q), q) ** 2), q) for q in sp]; q = min(sc, key=lambda t: t[0])[1]; print(f'   2025年後半で選んだ形 {q} / 元の誤差² {sc[0][0]:.3f} → {min(x[0] for x in sc):.3f}')
bb = M.fitL(U1 + U2); e0, e1 = er(UT, bb, fp(U1 + U2, bb, None), None), er(UT, bb, fp(U1 + U2, bb, q), q)
for nm, mk in (('全距離', [True] * len(UT)), ('2200m以上', [s['D'] >= 2200 for s in UT])): mk = np.array(mk); dd = e1[mk] ** 2 - e0[mk] ** 2; print(f'   2026年 {nm} {mk.sum()}レース: 平均誤差 元 {np.abs(e0[mk]).mean():.3f}秒 → {np.abs(e1[mk]).mean():.3f}秒 / 誤差²の差 {dd.mean():+.3f} (標準誤差 {dd.std()/mk.sum()**.5:.3f})')
# --- 4. 速い/遅いで順位が分かれるように: 位置取りの指標 × ペース ---
print('4. 前へ行く馬とペース(位置の指標: 近走の最初のコーナーの相対位置, 前ほど大きい)')
for d in D: s = PY[d['k']]; pos = -s['X'][:, 0]; x = d['x']; d['a'] = np.c_[x, x[:, 5] * s['y'], x[:, 4] * s['y']]; d['p'] = np.c_[x, pos, pos * s['y'], x[:, 4] * s['y']]
bx, ba, bp = tr(TR, 'x'), tr(TR, 'a'), tr(TR, 'p'); cmp('実際のペース×(4角4番手以内の割合) − ペースなし', lls(TE, 'a', ba), lls(TE, 'x', bx), TE); cmp('実際のペース×(最初のコーナーの位置) − ペースなし', lls(TE, 'p', bp), lls(TE, 'x', bx), TE)
XX, g, r = stack(D, 'p'); u = np.unique([d['day'] for d in D]); B = []
for _ in range(60): c = [D[i] for i in rng.integers(0, len(D), len(D))]; B.append(tr(c, 'p')[-3:])
bf = tr(D, 'p')[-3:]; print('   係数 位置 %+.2f / 位置×ペース(1秒遅いごと) %+.2f [%+.2f,%+.2f] / 伸び×ペース %+.2f' % (bf[0], bf[1], *np.percentile(np.array(B)[:, 1], [2.5, 97.5]), bf[2]))
for d in D: d['q'] = np.c_[d['x'], -PY[d['k']]['X'][:, 0]]
bq = tr(TR, 'q'); cmp('最初のコーナーの位置だけ(ペース不使用) − なし', lls(TE, 'q', bq), lls(TE, 'x', bx), TE); cmp('位置×実際のペースを足した分', lls(TE, 'p', bp), lls(TE, 'q', bq), TE)
