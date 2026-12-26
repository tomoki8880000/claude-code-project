"""スタミナ指数(①+②)と、別項目の③最後の伸びが、過去の長距離戦の好走と結びつくかを検証する（人気は不使用）。
使い方: python3 scripts/stamina.py data/jra_turf_1800plus_2024_2026.csv [反復=200]
定義は検証の前に決めたもの:
  成績 = γ×クラス − 勝ち馬との差(2000m換算の秒, 上限3)。γは同じ馬どうしの比較から推定。
  ① 距離: 馬ごとの「成績と距離(km)の傾き」。走数・距離の幅が少ないほど0に縮める(κ=0.5)
  ② 消耗戦: 上位3頭の上がり3Fが競馬場×距離の平均より0.5秒以上遅いレースで、4コーナー位置を調整した上がりがほかの馬より速かった秒数(走数+1で割って縮める)
  スタミナ指数 = ①と②をそれぞれ標準化して平均
  ③ 伸び: 近4走の(4コーナー順位−着順)/(頭数−1)の平均。指数には混ぜない
"""
import csv, sys, numpy as np
from collections import defaultdict
NB = int(sys.argv[2]) if len(sys.argv) > 2 else 200; rng = np.random.default_rng(4)
sec = lambda s: sum(float(x) * 60 ** i for i, x in enumerate(reversed(s.split(':'))))
R = defaultdict(list)
for r in csv.DictReader(open(sys.argv[1], encoding='utf-8')): R[r['date'], r['venue'], int(r['race_no'])].append(r)
keys = sorted(k for k in R if len(R[k]) >= 6); base = defaultdict(list); info = {}
for k in keys:
    v = R[k]; f3 = np.array([float(r['f_time']) if r['f_time'] else np.nan for r in v]); pl = np.array([int(r['place']) for r in v]); c4 = np.array([int(r['corner'].split('-')[-1]) for r in v]); n = len(v)
    tm = np.array([sec(r['time']) for r in v]); info[k] = dict(f3=f3, pl=pl, c4=c4, n=n, D=int(v[0]['distance']), cls=int(v[0]['cls']), top=np.nanmean(f3[pl <= 3]), m=np.minimum((tm - tm.min()) * 2000 / int(v[0]['distance']), 3), h=[r['horse'] for r in v])
    base[k[1], info[k]['D']].append(info[k]['top'])
# 上がりの位置調整: レース内中央値との差 ~ 4コーナー相対位置
A1 = np.concatenate([(i['c4'] - 1) / (i['n'] - 1) - .5 for i in info.values()]); B1 = np.concatenate([i['f3'] - np.nanmedian(i['f3']) for i in info.values()]); ok = np.abs(B1) < 4
pos = np.polyfit(A1[ok], B1[ok], 1)
# γ: 馬の固定効果つきで 差 ~ クラス
H = defaultdict(list)
for k in keys:
    for h, m in zip(info[k]['h'], info[k]['m']): H[h].append((info[k]['cls'], m))
x, y = [], []
for v in H.values():
    if len(v) > 1: a = np.array(v, float); a -= a.mean(0); x += list(a[:, 0]); y += list(a[:, 1])
g = max(np.dot(x, y) / np.dot(x, x), 0); print(f'レース {len(keys)} / クラス1段の差 {g:.3f}秒(2000m換算) / 位置による上がり {pos[0]:+.2f}秒')
P = defaultdict(list); J = defaultdict(lambda: [0, 0]); F = ['力', 'クラス', '初', 'スタミナ', '伸び', '前', '枠', '騎手', '3-4歳']
def feats(p):
    if not p: return [0, 0, 1, np.nan, np.nan, 0, 0]
    q = np.array(p, float)   # cls,m,D(km),tough,resid,close,front
    l = q[-4:]; perf = g * q[:, 0] - q[:, 1]; d = q[:, 2] - q[:, 2].mean(); s1 = (d @ (perf - perf.mean())) / (d @ d + .5); T = q[q[:, 3] == 1, 4]
    return [l[:, 1].mean(), l[:, 0].mean(), 0, s1, T.sum() / (len(T) + 1), l[:, 5].mean(), l[:, 6].mean()]
S = []
for k in keys:
    i = info[k]; v = R[k]; f = max(int(r['num']) for r in v); X = []
    for r in v: t, n = J[r['jockey']]; X.append(feats(P[r['horse']]) + [(int(r['num']) - 1) / max(f - 1, 1), (t + 8.8) / (n + 40) - .22, float(r['age'][-1] in '34')])
    S.append(dict(day=k[0], k=k, D=i['D'], X=np.array(X, float), pl=i['pl'], tough=i['top'] - np.mean(base[k[1], i['D']]) >= .5, cls=i['cls']))
    res = np.nan_to_num(np.nanmedian(i['f3']) + pos[0] * ((i['c4'] - 1) / (i['n'] - 1) - .5) + pos[1] - i['f3'])
    for j, r in enumerate(v):
        P[r['horse']].append((i['cls'], i['m'][j], i['D'] / 1000, S[-1]['tough'], np.clip(res[j], -3, 3), (i['c4'][j] - i['pl'][j]) / (i['n'] - 1), float(i['c4'][j] <= 4))); a = J[r['jockey']]; a[0] += i['pl'][j] <= 3; a[1] += 1
Z = np.vstack([s['X'] for s in S]); sd = np.nanstd(Z[:, 3]), np.nanstd(Z[:, 4]); mu = np.nanmean(Z[:, 3]), np.nanmean(Z[:, 4]); zc = lambda a, j: np.nan_to_num((a - mu[j]) / sd[j])
def final(X, split=False):   # 列: 力 クラス 初 (①,②|指数) 伸び 前 枠 騎手 年齢
    z1, z2 = zc(X[:, 3], 0), zc(X[:, 4], 1); st = np.c_[z1, z2] if split else ((z1 + z2) / 2)[:, None]
    return np.c_[X[:, :3], st, X[:, 5:]]
def prep(ds, split=False, tp=3):
    X, gg, day, i = [], [], [], 0
    for s in ds:
        x = final(s['X'], split)
        for p in range(1, tp + 1):
            kp = s['pl'] >= p; w = np.where(s['pl'][kp] == p)[0]
            if len(w) != 1 or kp.sum() < 2: continue
            X.append(x[kp] - x[kp][w[0]]); gg += [i] * int(kp.sum()); day.append(s['day']); i += 1
    return np.vstack(X), np.array(gg), np.array(day)
def fit(X, gg, n, wt=None, lam=1.):
    sdv = X.std(0) + 1e-9; Q = X / sdv; b = np.zeros(X.shape[1]); wt = np.ones(n) if wt is None else wt
    for _ in range(30):
        e = np.exp(np.clip(Q @ b, -30, 30)); p = e / np.bincount(gg, e, n)[gg]; w = wt[gg] * p; M = np.stack([np.bincount(gg, p * Q[:, j], n) for j in range(Q.shape[1])], 1)
        st = np.linalg.solve((Q * w[:, None]).T @ Q - (M * wt[:, None]).T @ M + lam * np.eye(len(b)), Q.T @ w + lam * b); b -= st
        if abs(st).max() < 1e-6: break
    return b / sdv
def est(ds, split=False, nb=NB):
    X, gg, day = prep(ds, split); n = len(day); days = np.unique(day); di = np.searchsorted(days, day)
    return fit(X, gg, n), np.array([fit(X, gg, n, np.bincount(rng.integers(0, len(days), len(days)), minlength=len(days))[di].astype(float)) for _ in range(nb)])
def ll(ds, b):
    X, gg, day = prep(ds); return -np.log(np.bincount(gg, np.exp(np.clip(X @ b, -30, 30)), len(day)))
if __name__ == '__main__':
    U = [s for s in S if s['day'] >= '20240701']; sets = [('2400m以上', [s for s in U if s['D'] >= 2400]), ('2400m以上・消耗戦', [s for s in U if s['D'] >= 2400 and s['tough']]), ('3000m以上', [s for s in U if s['D'] >= 3000]), ('中山2500m', [s for s in U if s['D'] == 2500 and s['k'][1] == '06']), ('対照:1800-2200m', [s for s in U if s['D'] <= 2200]), ('2400m以上・3勝以上', [s for s in U if s['D'] >= 2400 and s['cls'] >= 3])]
    for nm, ds in sets:
        if len(ds) < 10: print(nm, len(ds), '少なすぎ'); continue
        nb = NB if len(ds) < 800 else 60; b, B = est(ds, nb=nb); b2, B2 = est(ds, True, nb=nb); c = lambda v, V: f'{v:+.2f}[{np.percentile(V,2.5):+.2f},{np.percentile(V,97.5):+.2f}]'
        print(f'\n{nm}: {len(ds)}レース | スタミナ指数 {c(b[3],B[:,3])} | ① {c(b2[3],B2[:,3])} | ② {c(b2[4],B2[:,4])} | ③伸び {c(b[4],B[:,4])}'); print('   ', ' '.join(f'{f} {c(b[j],B[:,j])}' for j, f in enumerate(F) if j not in (3, 4)))
    L = sets[0][1]; tr = [s for s in L if s['day'] < '20260101']; te = [s for s in L if s['day'] >= '20260101']
    X, gg, d = prep(tr); b = fit(X, gg, len(d)); z = lambda j: (lambda Y: np.insert(fit(np.delete(Y, j, 1), gg, len(d)), j, 0) if isinstance(j, int) else None)(X)
    Xn = np.delete(X, [3, 4], 1); bn = fit(Xn, gg, len(d)); bn = np.r_[bn[:3], 0, 0, bn[3:]]; full = ll(te, b)
    print(f'\n検証(〜2025年で推定→2026年 {len(te)}レース) 全部 {full.mean():.4f}')
    for nm, bb in (('スタミナ抜き', z(3)), ('伸び抜き', z(4)), ('両方抜き', bn)): q = full - ll(te, bb); print(f'  {nm}との差 {q.mean():+.4f} (標準誤差 {q.std()/len(q)**.5:.4f})')
