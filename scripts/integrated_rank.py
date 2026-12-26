"""ペース予想(32章)とクッション値(33章)を組み込んだ順位（人気は不使用）。使い方: python3 scripts/integrated_rank.py → data/integrated_probs.csv, data/integrated_trios.csv
 ペースの影響(前×ペース, 伸び×ペース): JRA全場の芝1800m以上で推定し、中山のモデルに固定値として入れる
 クッション値の影響(前×軟らかさ, 伸び×軟らかさ): 中山で推定。軟らかさ = 9.6−クッション値(連続値)。前の効き方は1着と2・3着で分ける
 ペースは馬場・クラス・コースを調整した前半1100mの差(秒, プラス=遅い)。予想の幅ごと平均する
"""
import sys, io, csv, contextlib, numpy as np
from collections import defaultdict
sys.path.insert(0, 'scripts')
with contextlib.redirect_stdout(io.StringIO()):
    sys.argv = ['x', '1800']; import all_weights as A, final_rank as FR
    sys.argv = ['x', 'data/jra_turf_1800plus_2024_2026.csv']; import stamina as T
    sys.argv = ['x', '100']; import pace_model as M
rng = np.random.default_rng(21); PY = {(s['k'][0], s['k'][1], s['k'][2]): s for s in M.S}; NAMES = [A.NAME[h] for h in range(1, 17)]
CU = {(r['date'], r['venue']): float(r['cushion']) for r in csv.DictReader(open('data/jra_cushion_all.csv'))}
iS, iF, iJ, iZ = (A.F.index(x) for x in ('前', '前×軟', '騎手', '騎手枠')); K = len(A.F)
def fit(X, g, n, wt=None, off=None, lam=1.):
    sd = X.std(0) + 1e-9; Z = X / sd; b = np.zeros(Z.shape[1]); wt = np.ones(n) if wt is None else wt; off = 0 if off is None else off
    for _ in range(40):
        e = np.exp(np.clip(Z @ b + off, -30, 30)); p = e / np.bincount(g, e, n)[g]; w = wt[g] * p; m = np.stack([np.bincount(g, p * Z[:, j], n) for j in range(Z.shape[1])], 1)
        st = np.linalg.solve((Z * w[:, None]).T @ Z - (m * wt[:, None]).T @ m + lam * np.eye(len(b)), Z.T @ w + lam * b); b -= st
        if abs(st).max() < 1e-7: break
    return b / sd
def stack(ds, fx):
    X, g, day, i = [], [], [], 0
    for d in ds:
        for p in (1, 2, 3):
            kp = d['pl'] >= p; w = np.where(d['pl'][kp] == p)[0]
            if len(w) != 1 or kp.sum() < 2: continue
            x = fx(d, p)[kp]; X.append(x - x[w[0]]); g += [i] * int(kp.sum()); day.append(d['day']); i += 1
    return np.vstack(X), np.array(g), np.array(day)
def boot(ds, fx, nb, off=None, r=rng):
    X, g, day = stack(ds, fx); n = len(day); u = np.unique(day); di = np.searchsorted(u, day); o = None if off is None else off(ds)
    return fit(X, g, n, None, o), np.array([fit(X, g, n, np.bincount(r.integers(0, len(u), len(u)), minlength=len(u))[di].astype(float), o) for _ in range(nb)])
# --- 1. 全場: ペースの影響 ---
G = [dict(day=s['day'], pl=s['pl'], f=T.final(s['X']), y=PY[s['k']]['y']) for s in T.S if s['day'] >= '20240701' and s['k'] in PY]   # final列: 力 クラス 初 指数 伸び 前 枠 騎手 年齢
fg = lambda d, p: np.c_[d['f'], d['f'][:, 5] * d['y'], d['f'][:, 4] * d['y']]
gb, GB = boot(G, fg, 60); ci = lambda v, V: f'{v:+.2f} [{np.percentile(V,2.5):+.2f},{np.percentile(V,97.5):+.2f}]'
print(f'全場 {len(G)}レース: 前 {ci(gb[5],GB[:,5])} / 前×ペース(1秒遅いごと) {ci(gb[9],GB[:,9])} / 伸び {ci(gb[4],GB[:,4])} / 伸び×ペース {ci(gb[10],GB[:,10])}')
# --- 2. 中山: クッション値の影響 ---
TS = {x['k']: x for x in T.S}; N = []
for k, d in zip(sorted(A.R), A.D):
    k2 = (k[0], '06', k[1])
    if not (1800 <= d['dist'] <= 2500 and d['n'] >= 8 and d['day'] >= '20240301' and k2 in TS and k2 in PY): continue
    m = {r['horse']: x[5] for r, x in zip(T.R[k2], TS[k2]['X'])}; ok = [r for r in A.R[k] if r['place'].isdigit() and r['corner'] and r['time']]
    X = d['X'].copy(); X[:, iF] = 0; N.append(dict(day=d['day'], k=k2, pl=d['pl'], X=X, Xo=d['X'], L=np.array([m[r['horse']] for r in ok]), c=9.6 - CU[k[0], '06'], y=PY[k2]['y'], soft=float(CU[k[0], '06'] <= 8.5)))
EX = ['前(1着の上乗せ)', '前×軟らかさ', '前×軟らかさ(1着の上乗せ)', '伸び', '伸び×軟らかさ']
def fn(d, p):
    s, w = d['X'][:, iS], float(p == 1); Z = np.delete(d['X'], iF, 1); return np.c_[Z, s * w, s * d['c'], s * d['c'] * w, d['L'], d['L'] * d['c']]
def fo(d, p):   # 29章のモデル
    s, w = d['X'][:, iS], float(p == 1); return np.c_[d['Xo'], s * w, s * d['soft'] * w, d['L'], d['L'] * d['soft']]
fy = lambda d, p: np.c_[d['X'][:, iS] * d['y'], d['L'] * d['y']]
offf = lambda b2: (lambda ds: stack(ds, fy)[0] @ b2)
nm = [f for f in A.F if f != '前×軟'] + EX; jS, jJ, jZ = nm.index('前'), nm.index('騎手'), nm.index('騎手枠'); q = len(nm)
nb, NB = boot(N, fn, 200, offf(gb[9:11])); print(f'中山 {len(N)}レース:', ' / '.join(f'{x} {ci(nb[i],NB[:,i])}' for i, x in enumerate(nm) if i >= q - 5 or x == '前'))
for c in (10.0, 9.6, 8.6, 8.0): z = 9.6 - c; print(f'  クッション値{c}: 前の効き方 1着 {ci(nb[jS]+nb[q-5]+z*(nb[q-4]+nb[q-3]), NB[:,jS]+NB[:,q-5]+z*(NB[:,q-4]+NB[:,q-3]))} | 2-3着 {ci(nb[jS]+z*nb[q-4], NB[:,jS]+z*NB[:,q-4])} | 伸び {ci(nb[q-2]+z*nb[q-1], NB[:,q-2]+z*NB[:,q-1])}')
X9, g9, d9 = stack(N, lambda d, p: np.c_[fn(d, p), fy(d, p)]); u9 = np.unique(d9); i9 = np.searchsorted(u9, d9); b9 = fit(X9, g9, len(d9)); B9 = np.array([fit(X9, g9, len(d9), np.bincount(rng.integers(0, len(u9), len(u9)), minlength=len(u9))[i9].astype(float)) for _ in range(100)]); print('  (参考) 中山だけで測ったペースの影響: 前', ci(b9[q], B9[:, q]), '/ 伸び', ci(b9[q+1], B9[:, q+1]))
# --- 3. 2026年での検証 (1〜3着の並び1レースあたりの対数尤度) ---
def seq(d, U):   # U: 段階p→効用(複数シナリオなら列)
    o = 1.
    for p in (1, 2, 3):
        kp = d['pl'] >= p; w = d['pl'][kp] == p; e = np.exp(U(p)[kp]); e = e if e.ndim == 2 else e[:, None]; o = o * e[w].sum(0) / w.sum() / e.sum(0) if w.any() else o
    return np.log(np.mean(o))
tr, te = [d for d in N if d['day'] < '20260101'], [d for d in N if d['day'] >= '20260101']
Xg, gg, dg = stack([d for d in G if d['day'] < '20260101'], fg); g0 = fit(Xg, gg, len(dg))[9:11]; Utr = [s for s in M.U if s['k'][0] < '20260101']; pb = M.fitL(Utr); pa = M.fitP(Utr, pb); rs = np.array([s['y'] - np.dot(M.rf(s, pb), pa) for s in Utr]); rs = np.percentile(rs - rs.mean(), np.arange(2.5, 100, 5))
ft = lambda f, off=None: (lambda t: fit(t[0], t[1], len(t[2]), None, off))(stack(tr, f)); bo, bc, bp = ft(fo), ft(fn), ft(fn, offf(g0)(tr))
R0 = np.array([seq(d, lambda p: fo(d, p) @ bo) for d in te]); R1 = np.array([seq(d, lambda p: fn(d, p) @ bc) for d in te])
mix = lambda d, ys, b, g: (lambda p: (fn(d, p) @ b)[:, None] + (d['X'][:, iS] * g[0] + d['L'] * g[1])[:, None] * np.asarray(ys)[None])
R2 = np.array([seq(d, mix(d, np.dot(M.rf(PY[d['k']], pb), pa) + rs, bp, g0)) for d in te]); R3 = np.array([seq(d, mix(d, [d['y']], bp, g0)) for d in te])
print(f'検証 2026年 {len(te)}レース: 29章 {R0.mean():.3f}'); [print(f'  {n}: {r.mean():.3f} 29章との差 {(r-R0).mean():+.3f} (標準誤差 {(r-R0).std()/len(r)**.5:.3f})') for n, r in (('クッション値を連続値に', R1), ('＋予想ペース(実際に使う形)', R2), ('＋実際のペース(参考・レース前には分からない)', R3))]
# --- 4. 今年 ---
b = M.fitL(M.U); a = M.fitP(M.U, b); Ar = np.array([float(r['first_1100m']) - (M.bg[1] if r['going'] == '稍重' else 0) for r in csv.DictReader(open('data/arima_pace_2016_2025.csv', encoding='utf-8'))])
XX = np.array([M.hf(M.P[h], i / 15 - .5) for i, h in enumerate(NAMES)]); s0 = dict(X=XX, hab=np.array([(lambda v: v.sum() / (len(v) + 2) if len(v) else 0)(np.array([x[2] for x in M.P[h] if x[1]])) for h in NAMES]), n=16)
G1 = [np.dot(M.rf(x, b), a) for x in M.U if x['D'] >= 2200 and int(M.R[x['k']][0]['cls']) == 7]; mu = Ar.mean() - (M.cm['06', 2500] + (M.G(np.array([0]), np.array([7])) @ M.bg)[0]) + np.dot(M.rf(s0, b), a) - np.mean(G1)
res = np.array([x['y'] - np.dot(M.rf(x, b), a) for x in M.U if x['D'] >= 2200]); res -= res.mean(); ys = np.percentile(mu + res, np.arange(1, 100, 2)); al = np.sort([x['y'] for x in M.U if x['D'] >= 2200]); t1, t2 = np.percentile(al, [33.3, 66.7])
print(f'今年のペース(馬場などを調整した差): 中心 {mu:+.2f}秒 / 速い(<{t1:+.2f}) {np.mean(ys<t1):.0%} 中間 {np.mean((ys>=t1)&(ys<=t2)):.0%} 遅い(>{t2:+.2f}) {np.mean(ys>t2):.0%}')
L = np.array([np.mean([x[5] for x in T.P[h][-4:]]) for h in NAMES])
def table(c, wet, sig, yy, nb=nb, gp=gb[9:11]):
    X = A.now(0, wet); X[:, iF] = 0; bb = nb.copy()
    if not sig: bb[jJ] = bb[0] * FR.b2[0]; bb[jZ] = 0
    d = dict(X=X, L=L, c=9.6 - c); T3 = np.zeros((16,) * 3)
    for y in yy:
        e = [np.exp(fn(d, p) @ bb + (X[:, iS] * gp[0] + L * gp[1]) * y) for p in (1, 2)]; p1 = e[0] / e[0].sum()
        for i in range(16):
            z = e[1].copy(); z[i] = 0; pj = z / z.sum()
            for j in range(16):
                if j == i: continue
                v = z.copy(); v[j] = 0; T3[i, j] += p1[i] * pj[j] * v / v.sum()
    return T3 / len(yy)
if __name__ == '__main__':
    SC = [('稍重・クッション値8.0', 8.0, 1), ('稍重・クッション値8.6', 8.6, 1), ('良・クッション値9.0', 9.0, 0)]; w1 = csv.writer(open('data/integrated_probs.csv', 'w', newline='', encoding='utf-8')); w1.writerow(['ground', 'pace', 'jockey', 'num', 'horse', 'p1', 'p2', 'p3', 'top3']); w2 = csv.writer(open('data/integrated_trios.csv', 'w', newline='', encoding='utf-8')); w2.writerow(['ground', 'pace', 'trio', 'prob_skill', 'prob_signal', 'prob_mean'])
    for g, c, wet in SC:
        for pn, yy in (('全体', ys), ('速い', ys[ys < t1]), ('中間', ys[(ys >= t1) & (ys <= t2)]), ('遅い', ys[ys > t2])):
            TT = [table(c, wet, sg, yy) for sg in (0, 1)]; pr = [[t.sum((1, 2)), t.sum((0, 2)), t.sum((0, 1))] for t in TT]; t3 = [sum(p) for p in pr]; m = (t3[0] + t3[1]) / 2; o = np.argsort(-m)
            for sg in (0, 1): [w1.writerow([g, pn, ('skill', 'signal')[sg], h + 1, NAMES[h]] + [round(float(p[h]), 4) for p in pr[sg]] + [round(float(t3[sg][h]), 4)]) for h in range(16)]
            U = defaultdict(lambda: [0, 0])
            for sg in (0, 1):
                for i, j, k in zip(*np.nonzero(TT[sg])): U[tuple(sorted((i + 1, j + 1, k + 1)))][sg] += float(TT[sg][i, j, k])
            for k, v in sorted(U.items(), key=lambda kv: -sum(kv[1])): w2.writerow([g, pn, '-'.join(map(str, k)), round(v[0], 5), round(v[1], 5), round(sum(v) / 2, 5)])
            print(f'\n{g} / {pn}:', ' '.join(f'{h+1}({100*min(t3[0][h],t3[1][h]):.0f}-{100*max(t3[0][h],t3[1][h]):.0f})' for h in o)); print('   3頭', ' '.join(f"{'-'.join(map(str,k))}({50*sum(v):.1f})" for k, v in sorted(U.items(), key=lambda kv: -sum(kv[1]))[:6]))
            for q3 in range(3):
                f = [[h + 1 for h in np.argsort(-pr[sg][q3]) if pr[sg][q3][h] >= 1 / 16] for sg in (0, 1)]; mm = np.argsort(-(pr[0][q3] + pr[1][q3])) + 1
                if pn == '全体': print(f'   {q3+1}着 両方', [int(h) for h in mm if h in f[0] and h in f[1]], '片方', [int(h) for h in mm if (h in f[0]) != (h in f[1])])
