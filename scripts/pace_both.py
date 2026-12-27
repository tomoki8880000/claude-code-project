"""速い流れ・遅い流れの順位を並べ、外国馬(16)を分けて示す（基準はGⅠ全体の平均に戻したもの）。使い方: python3 scripts/pace_both.py"""
import sys, io, contextlib, numpy as np
sys.path.insert(0, 'scripts')
with contextlib.redirect_stdout(io.StringIO()): import integrated_rank as I
M = I.M; ys = np.dot(M.rf(I.s0, I.b), I.a) + I.res; q = np.percentile(ys, [33.3, 66.7]); w = M.cm['06', 2500] + (M.G(np.array([1]), np.array([7])) @ M.bg)[0]
print('ペースの中心 %.1f秒 / 速い側の中央 %.1f秒 / 遅い側の中央 %.1f秒' % (w + np.median(ys), w + np.median(ys[ys < q[0]]), w + np.median(ys[ys > q[1]])))
for nm, y in (('速い流れ', ys[ys < q[0]]), ('中くらい', ys[(ys >= q[0]) & (ys <= q[1])]), ('遅い流れ', ys[ys > q[1]])):
    T = np.mean([I.table(8.9, 1, s, y) for s in (0, 1)], 0); t3 = T.sum((1, 2)) + T.sum((0, 2)) + T.sum((0, 1)); o = [int(i) + 1 for i in np.argsort(-t3) if i != 15]
    print(nm, o, '| 3着内率', ' '.join(f'{i}:{t3[i-1]:.0%}' for i in o[:8]), '| 16(参考)', f'{t3[15]:.0%}')
