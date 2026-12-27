"""29章と同じモデルで「稍重・クッション値8.6以上」(12/27朝の馬場)の順位を出す（人気は不使用）。使い方: python3 scripts/rank_today.py → data/today_probs.csv"""
import sys, io, csv, contextlib, numpy as np
from collections import defaultdict
sys.path.insert(0, 'scripts')
with contextlib.redirect_stdout(io.StringIO()): import pattern_rank_late as Q
def probs(b, soft, wet):
    N = Q.A.now(soft, wet); e1, e2 = (np.exp(Q.ext(N, p, 'A', 'AC', Q.NOWL) @ b) for p in (1, 2)); T = np.zeros((16,) * 3); p1 = e1 / e1.sum()
    for i in range(16):
        q = e2.copy(); q[i] = 0; pj = q / q.sum()
        for j in range(16):
            if j != i: z = q.copy(); z[j] = 0; T[i, j] = p1[i] * pj[j] * z / z.sum()
    return T
w = csv.writer(open('data/today_probs.csv', 'w', newline='', encoding='utf-8')); w.writerow(['jockey', 'num', 'horse', 'p1', 'p2', 'p3', 'top3'])
TT = [probs(Q.sc(Q.M['AC'][0], s), 0, 1) for s in (0, 1)]; pr = [[t.sum((1, 2)), t.sum((0, 2)), t.sum((0, 1))] for t in TT]; t3 = [sum(p) for p in pr]
for s in (0, 1): [w.writerow([('skill', 'signal')[s], h + 1, Q.A.NAME[h + 1]] + [round(float(p[h]), 4) for p in pr[s]] + [round(float(t3[s][h]), 4)]) for h in range(16)]
print('3着以内', ' '.join(f'{h+1}({100*min(t3[0][h],t3[1][h]):.0f}-{100*max(t3[0][h],t3[1][h]):.0f})' for h in np.argsort(-(t3[0] + t3[1]))))
for c in range(3):
    o = np.argsort(-(pr[0][c] + pr[1][c])); f = [pr[s][c] >= 1 / 16 for s in (0, 1)]; print(f'{c+1}着 両方', [int(h) + 1 for h in o if f[0][h] and f[1][h]], '片方', [int(h) + 1 for h in o if f[0][h] != f[1][h]])
U = defaultdict(float)
for T in TT:
    for i, j, k in zip(*np.nonzero(T)): U[tuple(sorted((int(i) + 1, int(j) + 1, int(k) + 1)))] += float(T[i, j, k]) / 2
print('3頭', ' '.join(f"{'-'.join(map(str,k))}({100*v:.1f})" for k, v in sorted(U.items(), key=lambda x: -x[1])[:6]))
