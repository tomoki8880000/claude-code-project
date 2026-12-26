"""今年の有馬記念の前半ペースを3パターンに分ける。基準は有馬記念自体の過去10年の前半1100m。使い方: python3 scripts/pace_patterns.py"""
import sys, io, contextlib, csv, numpy as np
sys.path.insert(0, 'scripts'); sys.argv = ['x', '100']
with contextlib.redirect_stdout(io.StringIO()): import pace_model as M
b = M.fitL(M.U); a = M.fitP(M.U, b); rng = np.random.default_rng(3)
A = np.array([float(r['first_1100m']) - (M.bg[1] if r['going'] == '稍重' else 0) for r in csv.DictReader(open('data/arima_pace_2016_2025.csv', encoding='utf-8'))])
N = 'クロワデュノール ダノンデサイル エコロディノス アドマイヤテラ ファミリータイム ヴェルテンベルク コスモキュランダ メイショウタバル スティンガーグラス マスカレードボール レガレイラ ヘデントール ロブチェン ジュウリョクピエロ バステール ゴリアット'.split()
X = np.array([M.hf(M.P[h], i / 15 - .5) for i, h in enumerate(N)]); lp = [np.array([x[2] for x in M.P[h] if x[1]]) for h in N]
s = dict(X=X, hab=np.array([v.sum() / (len(v) + 2) if len(v) else 0 for v in lp]), n=16); d = np.dot(M.rf(s, b), a)
res = np.array([x['y'] - np.dot(M.rf(x, b), a) for x in M.U if x['D'] >= 2200]); res -= res.mean()
G1 = [np.dot(M.rf(x, b), a) for x in M.U if x['D'] >= 2200 and int(M.R[x['k']][0]['cls']) == 7]
d0 = d; d = d0 - np.mean(G1)   # GⅠの平均的なメンバーとの差(有馬記念の平均には、GⅠらしいメンバーの影響がすでに含まれるため)
print(f'有馬記念10年の平均(良に換算) {A.mean():.1f}秒 標準偏差 {A.std(ddof=1):.2f} / 今年のメンバーの差 {d0:+.2f} → 使う差 {d:+.2f} (2200m以上のG1の平均 {np.mean(G1):+.2f})')
for nm, w in (('良', 0), ('稍重', M.bg[1]), ('重', M.bg[2])):
    z = A.mean() + rng.normal(0, A.std(ddof=1) / 10 ** .5, 40000) + d + w + rng.choice(res, 40000)
    print(f'{nm}: 中心 {A.mean()+d+w:.1f} | 速い<66.5 {np.mean(z<66.5):.0%} 平均的 {np.mean((z>=66.5)&(z<=67.5)):.0%} 遅い>67.5 {np.mean(z>67.5):.0%} | 8割 {np.percentile(z,10):.1f}〜{np.percentile(z,90):.1f}')
# 先頭の馬別に見た組み合わせ
p = M.pl(X, b); print('7か8が先頭', round(p[6] + p[7], 2), '7・8・3のどれか', round(p[6] + p[7] + p[2], 2))
print('7と8がともに出たレース'); H = {}
for x in M.S:
    v = {r['horse']: r for r in M.R[x['k']]}
    if N[6] in v and N[7] in v:
        r7, r8 = v[N[6]], v[N[7]]; ld = [r['horse'] for r in M.R[x['k']] if r['corner'].split('-')[0] == '1']; print(' ', x['k'][:2], x['D'], r7['going'], '7:', r7['corner'], '着', r7['place'], '8:', r8['corner'], '着', r8['place'], '先頭', ld, f"ペース差(調整後) {x['y']:+.1f}")
# 似たメンバーのレース: 位置の平均が前2割以内の馬の数とペース
nf = np.array([np.sum(x['X'][:, 0] < -.25) for x in M.U]); y = np.array([x['y'] for x in M.U]); print('今年の「いつも前の馬」', int(np.sum(X[:, 0] < -.25)), [N[i] for i in np.where(X[:, 0] < -.25)[0]]); print({int(k): (int(np.sum(nf == k)), round(float(y[nf == k].mean()), 2)) for k in range(0, 6)})
# ペースと勝ち馬の4コーナー位置(2200m以上)
L = [(x['y'], x['k']) for x in M.U if x['D'] >= 2200]; q = np.array([t[0] for t in L]); w4 = np.array([int(M.R[k][0]['corner'].split('-')[-1]) for _, k in L]); t3 = np.array([np.mean([int(r['corner'].split('-')[-1]) <= 4 for r in M.R[k][:3]]) for _, k in L]); fr = np.array([np.mean([int(r['place']) <= 3 for r in M.R[k] if int(r['corner'].split('-')[0]) <= 3]) for _, k in L]); cut = np.percentile(q, [33.3, 66.7]); g = np.digitize(q, cut)
print('区切り', cut.round(2), '件数', np.bincount(g))
days = np.array([k[0] for _, k in L]); ud = np.unique(days); ix = {z: np.where(days == z)[0] for z in ud}
def st(I): return [np.mean(w4[I][g[I] == j] <= 4) for j in range(3)] + [np.mean(t3[I][g[I] == j]) for j in range(3)] + [np.mean(fr[I][g[I] == j]) for j in range(3)]
o = st(np.arange(len(L))); BB = np.array([st(np.concatenate([ix[z] for z in rng.choice(ud, len(ud))])) for _ in range(400)])
for i, nm in enumerate(('勝ち馬が4角4番手以内', '3着内で4角4番手以内の割合', '最初のコーナー3番手以内の馬の3着内率')): v = o[3*i:3*i+3]; df = BB[:, 3*i+2] - BB[:, 3*i]; print(nm, '速い/中間/遅い', [f'{x:.0%}' for x in v], f'遅い−速い {v[2]-v[0]:+.0%} [{np.percentile(df,2.5):+.0%},{np.percentile(df,97.5):+.0%}]')

c3 = np.rint(t3 * 3).astype(int)
for nm, ok in (('前残り(3着内の2頭以上が4角4番手以内)', c3 >= 2), ('前崩れ(0頭)', c3 == 0)): print(nm, '速い/中間/遅い', [f'{ok[g == j].mean():.0%}' for j in range(3)])
for i in (7, 6, 2, 4, 12): print(i + 1, N[i], '先頭のとき', lp[i].round(1))
for x in M.S:
    if x['k'][1] == '06' and x['D'] == 2500 and int(M.R[x['k']][0]['cls']) == 7: print(x['k'][0], 'メンバーによる差', round(float(np.dot(M.rf(x, b), a) - np.mean(G1)), 2), '実際(平均との差)', round(float(x['y'] + M.cm['06', 2500] + (M.G(np.array([0]), np.array([7])) @ M.bg)[0] - A.mean()), 2))
