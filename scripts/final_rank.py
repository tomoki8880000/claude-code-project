"""騎手・枠の効果を「同じ馬どうしの比較」(馬と競走の二元固定効果)で測り直し、最終順位を出す（人気は不使用）。
使い方: python3 scripts/final_rank.py   （all_weights.py のデータと推定器を使う）
"""
import sys, numpy as np
sys.path.insert(0, 'scripts'); sys.argv = ['x', '1800']
import all_weights as A
rng = np.random.default_rng(7); iJ, iG = A.F.index('騎手'), A.F.index('枠')
y, X, h, rc, dy = [], [], [], [], []; Hn = {}; q = 0
for k, d in zip(sorted(A.R), A.D):
    ok = [r for r in A.R[k] if r['place'].isdigit() and r['corner'] and r['time']]; w = min(A.sec(r['time']) for r in ok)
    if k[0] >= '20240301' and 1800 <= d['dist'] <= 2500:
        for r, x in zip(ok, d['X']): y.append(min(A.sec(r['time']) - w, 3.)); X.append([x[iJ], x[iG]]); h.append(Hn.setdefault(r['horse'], len(Hn))); rc.append(q); dy.append(k[0])
        q += 1
y, X, h, rc, dy = map(np.array, (y, X, h, rc, dy)); hc = np.bincount(h); m = hc[h] > 1
y, X, h, rc, dy = y[m], X[m], h[m], rc[m], dy[m]
def fe(w, two=True):
    Z = np.c_[y, X].astype(float)
    for _ in range(60 if two else 1):
        for g in ((h, rc) if two else (rc,)):
            s = np.bincount(g, w); s[s == 0] = 1; Z = Z - np.stack([np.bincount(g, w * Z[:, j])[g] / s[g] for j in range(3)], 1)
    return np.linalg.lstsq(Z[:, 1:] * np.sqrt(w)[:, None], Z[:, 0] * np.sqrt(w), rcond=None)[0]
one = np.ones(len(y)); U, inv = np.unique(h, return_inverse=True); b2, b1 = fe(one), fe(one, False)
B2 = np.array([fe(np.bincount(rng.integers(0, len(U), len(U)), minlength=len(U))[inv].astype(float)) for _ in range(300)])
ci = lambda v: '[%+.2f, %+.2f]' % tuple(np.percentile(v, [2.5, 97.5]))
print(f'2走以上の馬 {len(U)}頭 {len(y)}走')
for i, n in enumerate(('騎手(3着内率+10ポイント)', '枠(最内→大外)')):
    f = .1 if i == 0 else 1
    print(f'{n}: 馬を区別しない {b1[i]*f:+.2f}秒 → 同じ馬どうし {b2[i]*f:+.2f}秒 {ci(B2[:, i]*f)} = {-b2[i]*f/.55:+.1f}点')
days = np.array(sorted({d['day'] for d in A.ds}))
def score_coef(b, bj, raw):
    """推定は全項目で行い(騎手は馬の強さの調整役として残す)、順位付けでは騎手=同じ馬どうしの効果、騎手枠=0 に置き換える"""
    b = b.copy()
    if not raw: b[iJ] = b[0] * bj; b[A.F.index('騎手枠')] = 0
    return b
def run(tp, raw, nb=500):
    P, g, day = A.prep(A.ds, tp); n = len(day); di = np.searchsorted(days, day); r = np.random.default_rng(11)
    b0 = A.fit(P, g, n); b = score_coef(b0, b2[0], raw); u = A.PT * -b0[0]
    B = np.array([score_coef(A.fit(P, g, n, np.bincount(r.integers(0, len(days), len(days)), minlength=len(days))[di].astype(float)), B2[i % 300, 0], raw) for i in range(nb)])
    print(f"\n[{'1着' if tp==1 else '1〜3着'} / 騎手: {'推定値のまま' if raw else '同じ馬どうしの効果'}]")
    tr = [d for d in A.ds if d['day'] < '20260101']; te = [d for d in A.ds if d['day'] >= '20260101']; Xt, gt, dt = A.prep(tr, tp)
    print('  検証(2024-25年で推定→2026年)', round(A.ll(te, score_coef(A.fit(Xt, gt, len(dt)), b2[0], raw), tp), 3), '/ 差なし', round(A.ll(te, b * 0, tp), 3))
    for lab, so, we in (('8.5以下・稍重〜重', 1, 1), ('8.6以上・稍重', 0, 1), ('良', 0, 0)):
        N = A.now(so, we); s = N @ b; Bs = N @ B.T; rk = (-Bs).argsort(0).argsort(0) + 1
        print('  ', lab, ' '.join(f"{i+1}({(s[i]-s.max())/u:+.1f}|{np.percentile(rk[i],10):.0f}-{np.percentile(rk[i],90):.0f}|3内{100*np.mean(rk[i]<=3):.0f})" for i in np.argsort(-s)))
for tp in (3, 1):
    for raw in (False, True): run(tp, raw)
# ⑨ 有馬記念での騎手実績: 前年までの3着内率で翌年以降を予測できるか
import csv
from collections import defaultdict
P = defaultdict(list); G = defaultdict(list)
rows = [r for r in csv.DictReader(open('data/arima_rides_2016_2025.csv', encoding='utf-8')) if r['place'] != '取消']
for yr in range(2016, 2026):
    c = [r for r in rows if r['year'] == str(yr)]
    for r in c:
        p = P[r['jockey']]; t = int(r['place'].isdigit() and int(r['place']) <= 3)
        G['前年まで2騎乗以上・3着内率40%以上' if len(p) >= 2 and np.mean(p) >= .4 else '前年まで2騎乗以上・40%未満' if len(p) >= 2 else '2騎乗未満'].append(t)
    for r in c: P[r['jockey']].append(int(r['place'].isdigit() and int(r['place']) <= 3))
print(); [print('有馬', k, f'{sum(v)}/{len(v)} = {100*np.mean(v):.0f}%') for k, v in G.items()]
