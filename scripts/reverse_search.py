"""1-15-2を割り出せる見方があったかを逆から探す（人気は不使用）。使い方: python3 scripts/reverse_search.py → data/reverse_search.csv
 見方 = 使う項目の組み合わせ×学習に使うレース。すべての見方で (1)〜2025年で重みを推定し2026年のレースでの成績 (2)有馬記念の前日までで重みを推定し1-15-2の順位、を測る
"""
import os; [os.environ.setdefault(v, '1') for v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS')]
import sys, io, csv, contextlib, itertools, numpy as np
from multiprocessing import Pool
sys.path.insert(0, 'scripts')
with contextlib.redirect_stdout(io.StringIO()): import integrated_rank as I
A, T, M = I.A, I.T, I.M; NM = I.NAMES; pos = lambda k: -I.PY[k]['X'][:, 0]
# 今年の16頭
sA = A.now(0, 1); L = I.L; P0 = -I.s0['X'][:, 0]; 
# 中山のモデル: 項目のまとまり
F1 = list(A.F); c1 = [f for f in F1 if f not in ('力', '前×軟')]
def fa(d): return np.c_[d['Xo'], d['L'], pos(d['k'])]
DA = [dict(day=d['day'], pl=d['pl'], dist=I.PY[d['k']]['D'], x=fa(d)) for d in I.N]; NA = np.c_[sA, L, P0]; nA = F1 + ['伸び', '位置']; print('中山の項目', nA, len(DA))
# 全10場のモデル
nB = ['力', 'クラス', '初', 'スタミナ', '伸び', '前', '枠', '騎手', '3-4歳', '位置', '3歳']
DB = [dict(day=d['day'], pl=d['pl'], dist=I.PY[s['k']]['D'], x=np.c_[d['f'], pos(s['k'])]) for d, s in zip(I.G, [s for s in T.S if s['day'] >= '20240701' and s['k'] in I.PY])]; nB = nB[:-1]
jn = {1: 'C.デムーロ', 2: '戸崎 圭太', 3: '田口 貫太', 4: '岩田 康誠', 5: '菅原 明良', 6: '横山 典弘', 7: '丹内 祐次', 8: '武 豊', 9: 'T.マーカンド', 10: 'C.ルメール', 11: '岩田 望来', 12: 'A.プーシャン', 13: '松山 弘平', 14: '今村 聖奈', 15: '川田 将雅', 16: 'C.スミヨン'}
JS = next(k for k in T.J if k.startswith('戸崎'))[2:-2]
young = {1, 3, 10, 13, 14, 15}; raw = []
for h in range(1, 17): t, n = T.J.get(jn[h].replace(' ', JS), [0, 0]); raw.append(T.feats(T.P[NM[h-1]]) + [(h - 1) / 15, (t + 8.8) / (n + 40) - .22, float(h in young)]); n or print('騎手データなし', jn[h])
NB = np.c_[T.final(np.array(raw, float)), P0]; print('全場の項目', nB, len(DB))
def stk(ds):
    X, g, r, i = [], [], [], 0
    for q, d in enumerate(ds):
        for p in (1, 2, 3):
            kp = d['pl'] >= p; w = np.where(d['pl'][kp] == p)[0]
            if len(w) != 1 or kp.sum() < 2: continue
            X.append(d['x'][kp] - d['x'][kp][w[0]]); g += [i] * int(kp.sum()); r.append(q); i += 1
    return np.vstack(X), np.array(g), np.array(r)
def table(e):
    e = np.exp(e); S = e.sum(); Q = np.zeros((len(e),) * 3)
    for i in range(len(e)):
        for j in range(len(e)):
            if i != j: Q[i, j] = e[i] / S * e[j] / (S - e[i]) * e / (S - e[i] - e[j]); Q[i, j, [i, j]] = 0
    return Q
SET = {}
for nm, D, N, F in (('中山', DA, NA, nA), ('全場', DB, NB, nB)):
    for dn, f in (('1800m以上', lambda d: True), ('2200m以上', lambda d: d['dist'] >= 2200)): tr = [d for d in D if d['day'] < '20260101' and f(d)]; te = [d for d in D if d['day'] >= '20260101']; al = [d for d in D if f(d)]; SET[nm, dn] = (stk(tr), stk(te), stk(al), N, F, te)
def job(a):
    key, use = a; tr, te, al, N, F, ds = SET[key]; c = [F.index(x) for x in use]
    b = I.fit(tr[0][:, c], tr[1], len(tr[2])); l = -np.log(np.bincount(te[1], np.exp(np.clip(te[0][:, c] @ b, -30, 30)), len(te[2]))); q = np.bincount(te[2], l, len(ds))
    b = I.fit(al[0][:, c], al[1], len(al[2])); Q = table(N[:, c] @ b); U = sum(Q.transpose(p) for p in itertools.permutations(range(3))); v = Q[0, 14, 1]; u = U[0, 14, 1]; ii, jj, kk = np.triu_indices(16, 1)[0], None, None
    tri = np.array([U[x] for x in itertools.combinations(range(16), 3)]); t3 = Q.sum((1, 2)) + Q.sum((0, 2)) + Q.sum((0, 1)); o = np.argsort(-t3) + 1; return key, use, q, int((Q > v * (1 + 1e-9)).sum()) + 1, float(v), int((tri > u * (1 + 1e-9)).sum()) + 1, float(u), [int(x) for x in o[:5]]
if __name__ == '__main__':
    J = []
    for key in SET:
        F = SET[key][4]; opt = [f for f in F if f not in ('力', 'クラス', '初')]; fix = [f for f in F if f in ('力', 'クラス', '初')]
        for r in range(len(opt) + 1): J += [(key, fix + list(s)) for s in itertools.combinations(opt, r)]
    print('見方の数', len(J), {k: sum(j[0] == k for j in J) for k in SET}, 'CPU', os.cpu_count(), flush=True)
    with Pool(os.cpu_count()) as p: R = p.map(job, J, chunksize=16)
    w = csv.writer(open('data/reverse_search.csv', 'w', newline='', encoding='utf-8')); w.writerow(['data', 'distance', 'features', 'loglik_2026', 'rank_1_15_2_ordered', 'prob_ordered', 'rank_trio', 'prob_trio', 'top5'])
    for k, u, q, a, v, t, x, o in R: w.writerow([*k, ' '.join(u), round(q.mean(), 4), a, round(v, 6), t, round(x, 6), ' '.join(map(str, o))])
    for m in ('中山', '全場'):
        S = [r for r in R if r[0][0] == m]; q = np.array([r[2].mean() for r in S]); a = np.array([r[3] for r in S]); t = np.array([r[5] for r in S]); full = next(r for r in S if r[0][1] == '1800m以上' and len(r[1]) == len(SET[r[0]][4]))
        print(f'\n== {m} {len(S)}通り | 着順つき1位 {np.sum(a==1)} 10位以内 {np.mean(a<=10):.1%} 最良{a.min()}位 中央{np.median(a):.0f}位 / 3頭の組1位 {np.sum(t==1)} ({np.mean(t==1):.1%}) 3位以内 {np.mean(t<=3):.1%} 中央{np.median(t):.0f}位 | 過去の成績との順位相関 着順つき {np.corrcoef(np.argsort(np.argsort(-q)), np.argsort(np.argsort(a)))[0,1]:+.2f} 組 {np.corrcoef(np.argsort(np.argsort(-q)), np.argsort(np.argsort(t)))[0,1]:+.2f}')
        def sh(n, r): d = r[2] - full[2]; print(f'  {n}: {r[0][1]} {" ".join(r[1])} | 2026年の成績(全項目との差) {d.mean():+.3f} (標準誤差 {d.std()/len(d)**.5:.3f}) | 着順つき{r[3]}位 {100*r[4]:.2f}% 組{r[5]}位 {100*r[6]:.1f}% 上位{r[7]}')
        sh('全項目', full); [sh(f'過去の成績 {i+1}番', S[x]) for i, x in enumerate(np.argsort(-q)[:4])]; [sh(f'1-15-2が上 {i+1}番', S[x]) for i, x in enumerate(np.lexsort((-q, a))[:4])]
        g = q >= np.sort(q)[-len(q) // 10]; print(f'  過去の成績が上位1割の見方: 着順つき中央{np.median(a[g]):.0f}位 最良{a[g].min()}位 / 組 中央{np.median(t[g]):.0f}位 最良{t[g].min()}位')
        for f in [f for f in SET[m, '1800m以上'][4] if f not in ('力', 'クラス', '初')]: h = np.array([f in r[1] for r in S]); print(f'  {f}: 入れると 着順つき順位の中央 {np.median(a[~h]):.0f}→{np.median(a[h]):.0f} | 過去の成績 {q[h].mean()-q[~h].mean():+.3f}')
    # どの馬も同じ条件で: 2026年の過去レースで、実際の1-2-3着が何位だったか
    for key in (('中山', '1800m以上'), ('全場', '1800m以上')):
        tr, te, al, N, F, ds = SET[key]; b = I.fit(tr[0], tr[1], len(tr[2])); rk, tk, n5 = [], [], []
        for d in ds:
            i = [np.where(d['pl'] == p)[0] for p in (1, 2, 3)]
            if any(len(x) != 1 for x in i) or len(d['pl']) < 14: continue
            i = [int(x[0]) for x in i]; Q = table(d['x'] @ b); U = sum(Q.transpose(p) for p in itertools.permutations(range(3))); u = np.array([U[x] for x in itertools.combinations(range(len(d['pl'])), 3)]); rk.append((Q > Q[tuple(i)]).sum() + 1); tk.append((u > U[tuple(i)] * (1 + 1e-9)).sum() + 1); t3 = Q.sum((1, 2)) + Q.sum((0, 2)) + Q.sum((0, 1)); n5.append(set(i) <= set(np.argsort(-t3)[:5]))
        rk, tk = np.array(rk), np.array(tk); print(f'\n{key[0]} 2026年 14頭以上 {len(rk)}レース: 実際の着順が1位 {np.mean(rk==1):.1%} 10位以内 {np.mean(rk<=10):.1%} 50位以内 {np.mean(rk<=50):.1%} 中央{np.median(rk):.0f}位 / 3頭の組が1位 {np.mean(tk==1):.1%} 9位以内 {np.mean(tk<=9):.1%} / 1〜3着が上位5頭の中 {np.mean(n5):.1%}')
    for i in (1, 15, 2, 10, 13): print(i, NM[i-1], '全場の項目', dict(zip(nB, np.round(NB[i-1] , 2).tolist())), '| 走', [(x[0], round(float(x[1]), 1), x[2], round(float(x[5]), 2)) for x in T.P[NM[i-1]][-5:]])
