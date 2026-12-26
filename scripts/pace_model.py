"""前半のペース予想: (1)最初のコーナーで先頭に立つ馬 (2)前半1100mの時計(コース平均との差) を過去のレースから推定する。人気は不使用。
使い方: python3 scripts/pace_model.py [反復=100]
前半 = 2500mは最初の1100m、200mで割り切れる距離は最初の1000mを1.1倍した値。
"""
import csv, sys, numpy as np
from collections import defaultdict
NB = int(sys.argv[1]) if len(sys.argv) > 1 else 100; rng = np.random.default_rng(11)
L = {(r['date'], r['venue'], int(r['race_no'])): (int(r['distance']), [float(x) for x in r['laps'].split('-')]) for r in csv.DictReader(open('data/jra_turf_laps_2024_2026.csv', encoding='utf-8'))}
R = defaultdict(list)
for r in csv.DictReader(open('data/jra_turf_1800plus_2024_2026.csv', encoding='utf-8')): R[r['date'], r['venue'], int(r['race_no'])].append(r)
f1 = lambda D, l: sum(l[:5]) * 1.1 if D % 200 == 0 else sum(l[:6])
keys = sorted(k for k in R if len(R[k]) >= 6); wet = {'良': 0, '稍重': 1, '重': 2, '不良': 3}
cd = defaultdict(list)
for k in keys: cd[k[1], L[k][0]].append(f1(*L[k]))
cm = {c: np.mean(v) for c, v in cd.items()}
# コース平均との差を、馬場とクラスで調整した「ペース差」(マイナス=速い)
Y = np.array([f1(*L[k]) - cm[k[1], L[k][0]] for k in keys]); W = np.array([wet[R[k][0]['going']] for k in keys]); C = np.array([int(R[k][0]['cls']) for k in keys])
G = lambda w, c: np.c_[np.ones(len(w)), w == 1, w >= 2, c == 0, c >= 5, c == 7].astype(float)
bg = np.linalg.lstsq(G(W, C), Y, rcond=None)[0]; adj = Y - G(W, C) @ bg
print('馬場とクラスの影響(秒/1100m): 稍重 %+.2f 重以上 %+.2f 未勝利 %+.2f 重賞 %+.2f G1の上乗せ %+.2f' % tuple(bg[1:]))
P = defaultdict(list); FN = ['平均位置', '最前位置', '先頭率', '直近位置', '枠', '初', '位置の点×枠']
def hf(p, g):
    if not p: return [0, 0, 0, 0, g, 1, 0]
    q = np.array(p[-6:], float); w = .75 ** np.arange(len(q))[::-1]; m = (q[:, 0] @ w - 0) / (w.sum() + .5)
    return [m, q[:, 0].min(), (q[:, 1] @ w + .1) / (w.sum() + 1), q[-1, 0], g, 0, m * g]
S = []
for i, k in enumerate(keys):
    v = R[k]; n = len(v); f = max(int(r['num']) for r in v); c1 = np.array([int(r['corner'].split('-')[0]) for r in v])
    X = np.array([hf(P[r['horse']], (int(r['num']) - 1) / (f - 1) - .5) for r in v]); lp = [np.array([x[2] for x in P[r['horse']] if x[1]]) for r in v]
    S.append(dict(k=k, X=X, win=(c1 == c1.min()), y=adj[i], hab=np.array([a.sum() / (len(a) + 2) if len(a) else 0 for a in lp]), D=L[k][0], n=n))
    for j, r in enumerate(v): P[r['horse']].append(((c1[j] - 1) / (n - 1) - .5, float(c1[j] == c1.min()), adj[i]))
U = [s for s in S if s['k'][0] >= '20240701']
def fitL(ds, wt=None, lam=2.):
    X = np.vstack([s['X'] for s in ds]); g = np.repeat(np.arange(len(ds)), [len(s['X']) for s in ds]); t = np.concatenate([s['win'] / s['win'].sum() for s in ds]); n = len(ds); wt = np.ones(n) if wt is None else wt; b = np.zeros(X.shape[1])
    for _ in range(25):
        e = np.exp(X @ b); p = e / np.bincount(g, e, n)[g]; w = wt[g] * p; M = np.stack([np.bincount(g, p * X[:, j], n) for j in range(X.shape[1])], 1)
        d = np.linalg.solve((X * w[:, None]).T @ X - (M * wt[:, None]).T @ M + lam * np.eye(len(b)), X.T @ (wt[g] * t - w) - lam * b); b += d
        if abs(d).max() < 1e-7: break
    return b
pl = lambda X, b: (lambda e: e / e.sum())(np.exp(X @ b))
def rf(s, b):   # レース単位: 先行力の1番目・2番目(差が小さいほど競り合い), 逃げそうな馬のふだんのペース, 頭数
    u = np.sort(s['X'] @ b)[::-1]; p = pl(s['X'], b); return [1, u[0], u[1], u[2], p @ s['hab'], s['n'] - 14]
RN = ['定数', '1番目の先行力', '2番目の先行力', '3番目の先行力', '逃げ候補のふだんのペース', '頭数']
def fitP(ds, b, wt=None):
    Z = np.array([rf(s, b) for s in ds]); y = np.array([s['y'] for s in ds]); w = np.ones(len(y)) if wt is None else wt
    return np.linalg.solve((Z * w[:, None]).T @ Z + np.diag([0, 1, 1, 1, 1, 1.]), Z.T @ (w * y))
if __name__ == '__main__':
    tr = [s for s in U if s['k'][0] < '20260101']; te = [s for s in U if s['k'][0] >= '20260101']; b = fitL(tr); a = fitP(tr, b)
    for nm, ds in (('全距離', te), ('2200m以上', [s for s in te if s['D'] >= 2200])):
        pr = [pl(s['X'], b) for s in ds]; hit = np.mean([s['win'][p.argmax()] for s, p in zip(ds, pr)]); h3 = np.mean([s['win'][np.argsort(-p)[:3]].any() for s, p in zip(ds, pr)]); base = np.mean([1 / s['n'] for s in ds])
        q = np.array([np.dot(rf(s, b), a) for s in ds]); y = np.array([s['y'] for s in ds]); m0 = np.mean([s['y'] for s in tr])
        print(f'検証 2026年 {nm} {len(ds)}レース: 先頭の馬を当てた率 {hit:.0%}(でたらめ {base:.0%}) 上位3頭に含む {h3:.0%} | ペース 相関 {np.corrcoef(q,y)[0,1]:+.2f} 平均誤差 {np.abs(y-q).mean():.2f}秒 (使わない場合 {np.abs(y-m0).mean():.2f}秒)')
    b = fitL(U); a = fitP(U, b); days = sorted({s['k'][0] for s in U}); di = np.searchsorted(days, [s['k'][0] for s in U]); B = []; A = []
    for _ in range(NB): w = np.bincount(rng.integers(0, len(days), len(days)), minlength=len(days))[di].astype(float); B.append(fitL(U, w)); A.append(fitP(U, B[-1], w))
    A, B = np.array(A), np.array(B); c = lambda v, V: f'{v:+.2f}[{np.percentile(V,2.5):+.2f},{np.percentile(V,97.5):+.2f}]'
    print('先頭に立つ力:', ' '.join(f'{n} {c(b[j],B[:,j])}' for j, n in enumerate(FN))); print('ペース:', ' '.join(f'{n} {c(a[j],A[:,j])}' for j, n in enumerate(RN)))
    N = 'クロワデュノール ダノンデサイル エコロディノス アドマイヤテラ ファミリータイム ヴェルテンベルク コスモキュランダ メイショウタバル スティンガーグラス マスカレードボール レガレイラ ヘデントール ロブチェン ジュウリョクピエロ バステール ゴリアット'.split()
    X = np.array([hf(P[h], (i / 15) - .5) for i, h in enumerate(N)]); lp = [np.array([x[2] for x in P[h] if x[1]]) for h in N]; s = dict(X=X, hab=np.array([v.sum() / (len(v) + 2) if len(v) else 0 for v in lp]), n=16)
    p = pl(X, b); PB = np.array([pl(X, z) for z in B])
    for i in np.argsort(-p): print(f'{i+1:2d} {N[i]} 先頭 {p[i]:.0%} [{np.percentile(PB[:,i],2.5):.0%},{np.percentile(PB[:,i],97.5):.0%}] 位置 {X[i,0]+.5:.2f} 先頭で走った {len(lp[i])}回 そのときのペース差 {(lp[i].mean() if len(lp[i]) else 0):+.2f}')
    res = np.array([sx['y'] - np.dot(rf(sx, b), a) for sx in U]); r25 = np.array([sx['y'] - np.dot(rf(sx, b), a) for sx in U if sx['D'] >= 2200]); d = np.dot(rf(s, b), a); base = cm['06', 2500]
    print(f'中山2500m平均 {base:.1f}秒 ({len(cd["06",2500])}レース) メンバーによる差 {d:+.2f}秒 [{np.percentile([np.dot(rf(s,x),y) for x,y in zip(B,A)],2.5):+.2f},{np.percentile([np.dot(rf(s,x),y) for x,y in zip(B,A)],97.5):+.2f}] ばらつき(標準偏差) 全体{res.std():.2f} 2200m以上{r25.std():.2f}')
    for nm, w in (('良', 0), ('稍重', 1), ('重', 2)):
        m = base + (G(np.array([w]), np.array([7])) @ bg)[0] + d; z = m + r25 - r25.mean(); print(f'{nm}: 前半1100m 中心 {m:.1f}秒 / 速い(66.5未満) {np.mean(z<66.5):.0%} 平均的(66.5〜67.5) {np.mean((z>=66.5)&(z<=67.5)):.0%} 遅い(67.5超) {np.mean(z>67.5):.0%} / 8割の範囲 {np.percentile(z,10):.1f}〜{np.percentile(z,90):.1f}')
    print('有馬記念での答え合わせ', [(sx['k'][0][:4], '予想', round(base + (G(np.array([0]), np.array([7])) @ bg)[0] + np.dot(rf(sx, b), a), 1), '実際', round(sx['y'] + base + (G(np.array([0]), np.array([7])) @ bg)[0], 1)) for sx in U if sx['D'] == 2500 and sx['k'][1] == '06' and int(R[sx['k']][0]['cls']) == 7])
