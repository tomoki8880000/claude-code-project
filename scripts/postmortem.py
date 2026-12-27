"""有馬記念2026の外れた原因を検証する（人気は不使用）。使い方: python3 scripts/postmortem.py  (結果は data/jra/day/1227/r11.raw の値)"""
import sys, io, csv, contextlib, numpy as np
sys.path.insert(0, 'scripts')
with contextlib.redirect_stdout(io.StringIO()): import integrated_rank as I, pattern_rank_late as Q
M, A = I.M, I.A; rng = np.random.default_rng(5); NM = I.NAMES
fin = {1: 1, 15: 2, 2: 3, 16: 4, 6: 5, 13: 6, 9: 7, 12: 8, 4: 9, 10: 10, 11: 11, 8: 12, 5: 13, 3: 14, 14: 15, 7: 16}; c1 = {1: 4, 15: 16, 2: 5, 16: 14, 6: 12, 13: 6, 9: 10, 12: 14, 4: 7, 10: 7, 11: 12, 8: 1, 5: 7, 3: 3, 14: 10, 7: 2}
F1 = sum([7.0, 11.3, 11.6, 11.2, 11.5, 12.5]); rk = lambda v: np.argsort(np.argsort(v)).astype(float)
ci = lambda V: '[%+.2f, %+.2f]' % tuple(np.percentile(V, [2.5, 97.5]))
# 1. ペース
wetG1 = M.cm['06', 2500] + (M.G(np.array([1]), np.array([7])) @ M.bg)[0]; y = F1 - wetG1; mu = I.mu; z = mu + I.res
print(f'1. 前半1100m {F1:.1f}秒 / 予想の中心(稍重) {wetG1+mu:.1f}秒 / 差 {F1-wetG1-mu:+.1f}秒 / これ以上速くなる割合(事前) {np.mean(z <= y):.0%} | 調整後のペース差 {y:+.2f}')
print(f'   基準を有馬の10年平均でなくGⅠ全体にしていたら 中心 {wetG1+np.dot(M.rf(I.s0,I.b),I.a):.1f}秒, これ以上速くなる割合 {np.mean(np.dot(M.rf(I.s0,I.b),I.a)+I.res <= y):.0%}')
U = [s for s in M.U if s['D'] >= 2200]; e = np.array([s['y'] - np.dot(M.rf(s, I.b), I.a) for s in U]); print(f'   過去のGⅠ級2200m以上: 予想とのずれの平均の大きさ {np.abs(e).mean():.2f}秒, 2.4秒以上速く外れた割合 {np.mean(e <= -2.4):.0%} ({np.sum(e <= -2.4)}/{len(e)})')
ld = [(s, M.R[s['k']]) for s in M.S if any(r['horse'] == NM[7] and r['corner'].split('-')[0] == '1' for r in M.R[s['k']])]; print('   8が先頭だったレースのペース差', [round(float(s['y']), 1) for s, _ in ld])
# 2. 速い流れで前の馬はどうなるか
al = [(s['y'], M.R[s['k']]) for s in M.S if s['D'] >= 2200]
for nm, f in (('とても速い(-1.5秒以下)', lambda v: v <= -1.5), ('それ以外', lambda v: v > -1.5)):
    v = [r for q, r in al if f(q)]; p = [int(r['place']) <= 3 for w in v for r in w if int(r['corner'].split('-')[0]) <= 3]; nofront = [not any(int(r['place']) <= 3 and int(r['corner'].split('-')[0]) <= 3 for r in w) for w in v]; print(f'2. {nm}: {len(v)}レース 最初の角3番手以内の3着内率 {np.mean(p):.0%} / 3着内に1頭もいない {np.mean(nofront):.0%}')
h = list(range(1, 17)); print('   今回: 最初のコーナー順位と着順の順位相関 %.2f' % np.corrcoef(rk([c1[i] for i in h]), rk([fin[i] for i in h]))[0, 1])
# 3. 事前にペースが分かっていたら / どの順位表が近かったか
def score(T): return np.log(T[0, 14, 1]), T
def rep(nm, TT):
    T = (TT[0] + TT[1]) / 2; t3 = T.sum((1, 2)) + T.sum((0, 2)) + T.sum((0, 1)); o = [int(i) + 1 for i in np.argsort(-t3)]; k = [T[np.ix_(*[[0, 14, 1]] * 3)].sum()][0]
    print(f'   {nm}: 順位 {o[:8]} | 1-2-15 {100*k:.2f}% 着順つき {100*T[0,14,1]:.3f}% | 着順との順位相関 {np.corrcoef(rk(-t3), rk([fin[i] for i in h]))[0,1]:+.2f} | 10={o.index(10)+1}番手 16={o.index(16)+1}番手')
def base(soft, wet, sig, zero=()):
    b = Q.sc(Q.M['AC'][0], sig).copy(); N = Q.A.now(soft, wet)
    e1, e2 = (np.exp(Q.ext(N, p, 'A', 'AC', Q.NOWL) @ np.where(np.isin(np.arange(len(b)), zero), 0, b)) for p in (1, 2)); T = np.zeros((16,) * 3); p1 = e1 / e1.sum()
    for i in range(16):
        q = e2.copy(); q[i] = 0; pj = q / q.sum()
        for j in range(16):
            if j != i: w = q.copy(); w[j] = 0; T[i, j] = p1[i] * pj[j] * w / w.sum()
    return T
print('3. 順位表どうしの比較'); rep('今朝の馬場(採用していた順位)', [base(0, 1, 0), base(0, 1, 1)]); rep('  騎手の腕だけ', [base(0, 1, 0)] * 2); rep('  騎手を手がかりに', [base(0, 1, 1)] * 2)
for p in 'ABCD': rep(f'パターン{p}', [Q.probs(p, Q.sc(Q.M['BD' if p in 'BD' else 'AC'][0], s)) for s in (0, 1)])
rep('ペース組み込み(予想ペース)', [I.table(8.9, 1, s, I.ys) for s in (0, 1)]); rep('ペース組み込み(実際のペース)', [I.table(8.9, 1, s, [y]) for s in (0, 1)])
# 4. 仕組みの偏り: 〜2025年で推定し2026年の中山で、3着内率の予測と実際を比べる
fo = I.fo; X, g, d = I.stack(I.tr, fo); b = I.fit(X, g, len(d)); row = []
for q in I.te:
    P = None; e1, e2 = np.exp(fo(q, 1) @ b), np.exp(fo(q, 2) @ b); n = len(e1); p1 = e1 / e1.sum(); t = p1.copy(); S2 = e2.sum()
    for i in range(n):
        pj = e2 / (S2 - e2[i]); pj[i] = 0; t += p1[i] * pj
        for j in range(n):
            if j != i: w = e2 / (S2 - e2[i] - e2[j]); w[[i, j]] = 0; t += p1[i] * pj[j] * w
    ok = [r for r in A.R[q['k'][0], q['k'][2]] if r['place'].isdigit() and r['corner'] and r['time']]
    for r, tt, x, pl in zip(ok, t, q['Xo'], q['pl']): row.append((q['day'], r['jockey'], tt, pl <= 3, x[I.iJ], x[A.F.index('力')], A.Jk[r['jockey']][1]))
dy = np.array([r[0] for r in row]); jo = np.array([r[1] for r in row]); pr = np.array([r[2] for r in row]); ac = np.array([float(r[3]) for r in row]); sj = np.array([r[4] for r in row]); nr = np.array([r[6] for r in row]); ud = np.unique(dy)
def cal(nm, m):
    m = np.asarray(m); B = []
    for _ in range(400): u = rng.choice(ud, len(ud)); w = np.array([np.sum(u == x) for x in ud])[np.searchsorted(ud, dy)]; B.append(np.sum(w * m * (ac - pr)) / max(np.sum(w * m), 1))
    print(f'   {nm}: {m.sum()}頭 予測 {pr[m].mean():.0%} 実際 {ac[m].mean():.0%} 差 {100*np.mean(B):+.0f}ポイント [{100*np.percentile(B,2.5):+.0f},{100*np.percentile(B,97.5):+.0f}]')
print(f'4. 2026年の中山{len(I.te)}レースでの予測と実際(3着内率)'); cal('全体', pr > -1); cal('C.ルメール', jo == 'C.ルメール'); cal('騎手の点が上位1割', sj >= np.percentile(sj, 90)); cal('予測が40%以上の馬', pr >= .4); cal('騎手の中山芝の騎乗が2024年から30回未満', nr < 30); cal('予測が10%未満の馬', pr < .1)
# 5. 10と16の点の内訳
bb = Q.M['AC'][0]; N = Q.A.now(0, 1); K = len(A.F); con = N * bb[:K]; m = con.mean(0); print('5. 16頭の平均との差(1着〜3着共通の項目, 対数オッズ)')
for i in (10, 16, 15, 1, 2): v = con[i-1] - m; print(f'   {i} {NM[i-1]}:', ' '.join(f'{f}{v[j]:+.2f}' for j, f in enumerate(A.F) if abs(v[j]) >= .08), f'伸び{(Q.NOWL[i-1,0]-Q.NOWL[:,0].mean())*bb[K+2]:+.2f}')
