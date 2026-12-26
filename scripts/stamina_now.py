"""今年の16頭のスタミナ指数(①②)と③最後の伸び、③を順位に足したときの動きを出す。使い方: python3 scripts/stamina_now.py"""
import sys, io, contextlib, numpy as np
sys.path.insert(0, 'scripts'); sys.argv = ['x', 'data/jra_turf_1800plus_2024_2026.csv', '200']
import stamina as T
with contextlib.redirect_stdout(io.StringIO()):
    sys.argv = ['x', '1800']; import all_weights as A
L = [s for s in T.S if s['day'] >= '20240701' and s['D'] >= 2400]; b, B = T.est(L, nb=200)
u = -b[0] * .55 * 2000 / 2500; print(f'1点(2500mで0.55秒)= {u:.2f}対数オッズ')
print(f'③の係数 {b[4]:+.2f} [{np.percentile(B[:,4],2.5):+.2f},{np.percentile(B[:,4],97.5):+.2f}] / スタミナ指数 {b[3]:+.2f} → 指数が1標準偏差高いと {b[3]/u:+.2f}点 [{np.percentile(B[:,3],2.5)/u:+.2f},{np.percentile(B[:,3],97.5)/u:+.2f}]')
V = {}
for h in range(1, 17):
    p = T.P[A.NAME[h]]; f = np.array([T.feats(p)], float); z1, z2 = T.zc(f[:, 3], 0)[0], T.zc(f[:, 4], 1)[0]; c = 0 if np.isnan(f[0, 4]) else np.mean([x[5] for x in p[-4:]]) if p else np.nan
    c = np.mean([x[5] for x in p[-4:]]) if p else np.nan; V[h] = ((z1 + z2) / 2, z1, z2, c); print(f"{h:2d} {A.NAME[h]} 走数{len(p)}(2400m以上{sum(x[2]>=2.4 for x in p)},消耗戦{sum(x[3] for x in p)}) 指数{V[h][0]:+.2f} ①{z1:+.2f} ②{z2:+.2f} ③{c:+.2f} → ③の点 {b[4]*c/u:+.2f}")
