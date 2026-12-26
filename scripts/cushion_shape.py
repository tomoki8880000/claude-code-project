"""クッション値とレース展開そのもの(ペース・隊列・伸び)の関係。JRA全場の芝1800m以上。人気は不使用。使い方: python3 scripts/cushion_shape.py
同じ競馬場×距離どうしで比べ(固定効果)、クラス・頭数を調整し、クッション値が1.0軟らかいときの変化を出す。区間は開催日ごとの再抽出。"""
import csv, numpy as np
from collections import defaultdict
rng = np.random.default_rng(8); rd = lambda f: csv.DictReader(open(f, encoding='utf-8')); sec = lambda s: sum(float(x) * 60 ** i for i, x in enumerate(reversed(s.split(':'))))
C = {(r['date'], r['venue']): (float(r['cushion']), float(r['moisture_4c']) if r['moisture_4c'] else np.nan) for r in rd('data/jra_cushion_all.csv')}
L = {(r['date'], r['venue'], r['race_no']): (int(r['distance']), [float(x) for x in r['laps'].split('-')]) for r in rd('data/jra_turf_laps_2024_2026.csv')}
R = defaultdict(list)
for r in rd('data/jra_turf_1800plus_2024_2026.csv'): R[r['date'], r['venue'], r['race_no']].append(r)
O = ['勝ち時計(2000m換算の秒)', '前半(1000m換算の秒)', '中間(200mあたり秒)', '最後の600m(秒)', '最後の600m−それ以前(200mあたり秒)', '最も緩んだ区間(平均より遅い秒)', '勝ち馬の上がり3F(秒)', '上がり3Fの馬ごとの差(標準偏差・秒)', '1着と真ん中の馬の差(秒)', '勝ち馬の4角順位(頭数比%)', '勝ち馬が4角4番手以内(%)', '最初のコーナー3番手以内の馬の3着内率(%)', '4角の順位と着順の一致(順位相関×100)', '最初→4角で順位が動いた幅(頭数比%)', '上がり最速の馬の勝率(%)']
X, Y, M = [], [], []; rk = lambda v: np.argsort(np.argsort(v, kind='stable'), kind='stable').astype(float)
for k, v in sorted(R.items()):
    n = len(v)
    if n < 6: continue
    D, l = L[k]; pl = np.array([int(r['place']) for r in v]); a = np.array([[int(x) for x in (r['corner'].split('-')[0], r['corner'].split('-')[-1])] for r in v]); f3 = np.array([float(r['f_time']) if r['f_time'] else np.nan for r in v]); tm = np.array([sec(r['time']) for r in v])
    fst = sum(l[:5]) if D % 200 == 0 else sum(l[:6]) / 1.1; body = l[1:-3]; mid = l[(5 if D % 200 == 0 else 6):-3]; l3 = sum(l[-3:]); w = pl == 1; per = (np.sum(l) - l[0] - l3) / len(body)
    Y.append([tm.min() * 2000 / D, fst, np.mean(mid) if mid else np.nan, l3, l3 / 3 - per, max(l[1:-1]) - np.mean(l[1:]), f3[w][0], np.nanstd(np.where(f3 - np.nanmedian(f3) < 4, f3, np.nan)), np.median(tm) - tm.min(), 100 * (a[w, 1][0] - 1) / (n - 1), 100. * (a[w, 1][0] <= 4), 100 * np.mean(pl[a[:, 0] <= 3] <= 3), 100 * np.corrcoef(rk(a[:, 1]), rk(pl))[0, 1], 100 * np.mean(abs(a[:, 0] - a[:, 1])) / (n - 1), 100. * (f3[w][0] <= np.nanmin(f3))])
    c = int(v[0]['cls']); X.append([c == 0, c >= 4, c >= 6, n]); M.append((k[0], k[1], D, C[k[0], k[1]][0], C[k[0], k[1]][1], v[0]['going'], c))
X, Y = np.array(X, float), np.array(Y, float); cu = np.array([m[3] for m in M]); mo = np.array([m[4] for m in M]); go = np.array([m[5] for m in M]); day = np.array([m[0] + m[1] for m in M]); crs = np.array([f'{m[1]}{m[2]}' for m in M]); ven = np.array([m[1] for m in M]); dist = np.array([m[2] for m in M])
def beta(ix, extra=None):   # コース固定効果 + 調整 → クッション値が1.0下がったときの変化
    Z = np.c_[-cu[ix], X[ix]] if extra is None else np.c_[-cu[ix], X[ix], extra[ix]]; g = np.unique(crs[ix], return_inverse=True)[1]; out = []
    for j in range(Y.shape[1]):
        ok = ~np.isnan(Y[ix, j]) & ~np.isnan(Z).any(1); z = np.c_[Z[ok], Y[ix, j][ok]]; h = g[ok]; cn = np.bincount(h, minlength=g.max() + 1); z = z - np.stack([np.bincount(h, z[:, q], g.max() + 1) for q in range(z.shape[1])], 1)[h] / cn[h][:, None]
        out.append(np.linalg.lstsq(z[:, :-1], z[:, -1], rcond=None)[0][0])
    return np.array(out)
def run(nm, mask, extra=None, nb=200):
    ix = np.where(mask)[0]; b = beta(ix, extra); u, inv = np.unique(day[ix], return_inverse=True); G = [ix[inv == i] for i in range(len(u))]; B = np.array([beta(np.concatenate([G[i] for i in rng.integers(0, len(G), len(G))]), extra) for _ in range(nb)])
    print(f'\n■ {nm}: {len(ix)}レース {len(u)}日'); [print(f"  {'*' if (lo:=np.percentile(B[:,j],2.5))*(hi:=np.percentile(B[:,j],97.5))>0 else ' '} {O[j]} {b[j]:+.2f} [{lo:+.2f},{hi:+.2f}]") for j in range(len(O))]
if __name__ == '__main__':
    A = np.ones(len(cu), bool); W = np.c_[go == '稍重', (go == '重') | (go == '不良')].astype(float)
    run('全場(クッション値が1.0軟らかいとき)', A); run('中山のみ', ven == '06'); run('全場 2200m以上', dist >= 2200); run('良馬場だけ', go == '良'); run('馬場発表の違いを差し引いた、クッション値だけの分', A, W)
    s = ven == '06'
    print('\n中山: 帯ごとの平均(クラス・距離・頭数を調整)'); Z = np.c_[[(crs == q).astype(float) for q in np.unique(crs[s])]].T; Q = np.c_[Z, X - X[s].mean(0)]
    bn = np.digitize(cu, [8.6, 9.6]); print('レース数', [int(np.sum(s & (bn == i))) for i in range(3)])
    for j in range(len(O)):
        T = np.c_[Q, bn == 0, bn == 2][s].astype(float); ok = ~np.isnan(Y[s, j]); co = np.linalg.lstsq(T[ok], Y[s, j][ok], rcond=None)[0]; m = np.nanmean(Y[s & (bn == 1), j]); print(f'  {O[j]}: 軟(8.5以下) {m+co[-2]:.2f} / 中(8.6-9.5) {m:.2f} / 硬(9.6以上) {m+co[-1]:.2f}')
    ok = ~np.isnan(mo); dm = lambda v: v - np.array([np.mean(v[ok & (ven == q)]) if (ok & (ven == q)).any() else 0 for q in ven]); print('\nクッション値と含水率の相関(競馬場ごとの平均との差)', round(float(np.corrcoef(dm(cu)[ok], dm(mo)[ok])[0, 1]), 2), '| 馬場発表別のクッション値(中山)', {g: (int(np.sum(s & (go == g))), round(float(cu[s & (go == g)].mean()), 1), cu[s & (go == g)].min(), cu[s & (go == g)].max()) for g in ('良', '稍重', '重', '不良') if (s & (go == g)).any()})
    ot = np.where(ven != '06')[0]; nk = np.where(ven == '06')[0]; b0, b1 = beta(nk), beta(ot); f = lambda ix: [ix[day[ix] == d] for d in np.unique(day[ix])]; g0, g1 = f(nk), f(ot); smp = lambda g: np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))]); B0 = np.array([beta(smp(g0)) for _ in range(200)]); B1 = np.array([beta(smp(g1)) for _ in range(200)]); print('\n中山とほかの9場の違い')
    for j in (1, 3, 10, 11, 14): print(f'  {O[j]}: 中山 {b0[j]:+.2f} / ほか {b1[j]:+.2f} [{np.percentile(B1[:,j],2.5):+.2f},{np.percentile(B1[:,j],97.5):+.2f}] / 差 {b0[j]-b1[j]:+.2f} [{np.percentile(B0[:,j]-B1[:,j],2.5):+.2f},{np.percentile(B0[:,j]-B1[:,j],97.5):+.2f}]')
