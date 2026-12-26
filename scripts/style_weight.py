"""「前で回る力」の重みを過去データから推定する（条件付きロジット、人気は不使用）。
各出走馬について、そのレースより前の中山芝の近4走までから
  s = 4コーナー4番手以内だった割合, a = 勝ち馬との差の平均(秒, 上限3秒) を作り、
同じレースの中で勝った馬(または3着以内の馬)を s, a で説明する。軟 = クッション値8.5以下。
"""
import csv, sys, numpy as np
from collections import defaultdict
rng = np.random.default_rng(2)
sec = lambda s: sum(float(x) * 60 ** i for i, x in enumerate(reversed(s.split(':'))))
R = defaultdict(list)
for r in csv.DictReader(open('data/nakayama_turf_corners_2024_2026.csv', encoding='utf-8')): R[r['date'], int(r['race_no'])].append(r)
H = defaultdict(list); D = []
for k in sorted(R):
    ok = [r for r in R[k] if r['place'].isdigit() and r['corner'] and r['time']]
    w = min(sec(r['time']) for r in ok); X = []
    for r in ok:
        p = H[r['horse']][-4:]
        X.append([np.mean([x[0] for x in p]) if p else 0, np.mean([x[1] for x in p]) if p else 0, 0. if p else 1.])
    pl = np.array([int(r['place']) for r in ok])
    D.append(dict(day=k[0], c=float(ok[0]['cushion']), dist=int(ok[0]['distance']), X=np.array(X), pl=pl, n=len(ok)))
    for r in ok: H[r['horse']].append((int(r['corner'].split('-')[-1]) <= 4, min(sec(r['time']) - w, 3.)))
def design(d, inter):
    s, a, m = d['X'].T
    z = (d['c'] <= 8.5) if inter == 'soft' else (9.6 - d['c'])
    return np.c_[s, a, m, s * z, m * z]
def prep(ds, inter, top):
    X, off, g = [], [], []; i = 0
    for d in ds:
        x = design(d, inter)
        for p in range(1, top + 1):          # top=3 は1〜3着を順に選ぶ(順位ロジット)
            keep = d['pl'] >= p; win = np.where(d['pl'][keep] == p)[0]
            if len(win) != 1 or keep.sum() < 2: continue
            xx = x[keep]; X.append(xx - xx[win[0]]); g += [i] * len(xx); i += 1
    return np.vstack(X), np.array(g), i
def fit(X, g, n, wt=None, ridge=1e-3):
    b = np.zeros(X.shape[1]); wt = np.ones(n) if wt is None else wt
    for _ in range(40):
        e = np.exp(np.clip(X @ b, -30, 30)); S = np.bincount(g, e, n); p = e / S[g]; w = wt[g] * p
        G = X.T @ w + ridge * b; M = np.stack([np.bincount(g, p * X[:, j], n) for j in range(X.shape[1])], 1)
        Hh = (X * w[:, None]).T @ X - (M * wt[:, None]).T @ M + ridge * np.eye(len(b)); st = np.linalg.solve(Hh, G); b -= st
        if abs(st).max() < 1e-7: break
    return b
for MIN in (0, 1800):
    ds = [d for d in D if d['dist'] >= MIN and d['dist'] <= 2500 and d['n'] >= 8 and d['day'] >= '20240301']
    days = sorted({d['day'] for d in ds}); by = {k: [d for d in ds if d['day'] == k] for k in days}
    known = sum((d['X'][:, 2] == 0).sum() for d in ds); tot = sum(d['n'] for d in ds)
    print(f"\n=== {MIN}m以上 {len(ds)}レース(軟{sum(d['c']<=8.5 for d in ds)}) 過去走あり {known}/{tot}頭")
    for lab, f in (('軟', lambda c: c <= 8.5), ('中', lambda c: 8.5 < c <= 9.5), ('硬', lambda c: c > 9.5)):
        o = []
        for q, t in (('s>=.6', lambda s: s >= .6), ('0<s<.6', lambda s: (s > 0) & (s < .6)), ('s=0', lambda s: s == 0)):
            z = np.concatenate([d['pl'][(d['X'][:, 2] == 0) & t(d['X'][:, 0])] for d in ds if f(d['c'])]); o.append(f'{q}: {len(z)}頭 勝{100*np.mean(z==1):.1f}% 複{100*np.mean(z<=3):.1f}%')
        print(lab, ' / '.join(o))
    for top in (1, 3):
        for inter in ('soft', 'lin'):
            X, g, n = prep(ds, inter, top); b = fit(X, g, n)
            P = [prep(by[k], inter, top) if by[k] else None for k in days]; B = []
            # 開催日ブートストラップ: 日ごとの重みで再推定
            dayidx = np.concatenate([[i] * P[i][2] for i in range(len(days))]).astype(int)
            for _ in range(300):
                wd = np.bincount(rng.integers(0, len(days), len(days)), minlength=len(days)); B.append(fit(X, g, n, wd[dayidx].astype(float), 1e-2))
            B = np.array(B); q = lambda v: '%+.2f [%+.2f,%+.2f]' % (v[0], *np.percentile(v[1], [2.5, 97.5]))
            print('1着' if top == 1 else '1-3着', inter, '| s', q((b[0], B[:, 0])), '| a/秒', q((b[1], B[:, 1])), '| s×軟さ', q((b[3], B[:, 3])), '| 軟での合計s', q((b[0] + b[3], B[:, 0] + B[:, 3])) if inter == 'soft' else '')
