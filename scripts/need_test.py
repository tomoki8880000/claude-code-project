"""過去成績が何レース分あれば使えるか（JRAの芝1800m以上で確認）。同じ検証レースを、直前のNレースだけを知っている状態で予想する。使い方: python3 scripts/need_test.py"""
import sys, numpy as np
sys.path.insert(0, 'scripts'); import predict as P
I = P.load('data/jra_turf_1800plus_2024_2026.csv'); ks = sorted(I); cut = '20260901'; pre = [k for k in ks if k[0] < cut]; te = [k for k in ks if k[0] >= cut]; print('検証', len(te), 'レース')
for n in (100, 200, 400, 800, 1600, len(pre)):
    u = {k: I[k] for k in pre[-n:] + te}; S, *_ = P.build(u, P.levels(u, cut)); tr = [s for s in S if s['day'] < cut and s['seen'] >= .5]; t = [s for s in S if s['day'] >= cut]
    if len(tr) < 20: print(n, '学習できるレースが', len(tr), 'だけ: 不可'); continue
    b = P.fit(tr); d = P.ll(t, b) - P.ll(t, b * 0); hit = np.mean([len(set(np.argsort(-P.top3(P.table(s['x'] @ b)))[:5]) & set(np.where(s['pl'] <= 3)[0])) >= 3 for s in t]); print(f'直前{n}レース(学習に使えたのは{len(tr)}): 当てずっぽうとの差 {d.mean():+.3f} (標準誤差 {d.std()/len(d)**.5:.3f}) / 上位5頭の中で決着 {hit:.1%}')
