"""クッション値と展開（位置取り・枠・上がり・時計）の関係を検証する（人気は不使用）。
使い方: python3 scripts/cushion_analysis.py [最低距離=1800]
誤差は「開催日」を単位にしたブートストラップ（同じ日のレースは同じ馬場なので独立と見なさない）。
"""
import csv, sys, numpy as np
from collections import defaultdict
MIN = int(sys.argv[1]) if len(sys.argv) > 1 else 1800
rng = np.random.default_rng(1)
sec = lambda s: sum(float(x) * 60 ** i for i, x in enumerate(reversed(s.split(':'))))
R = defaultdict(list)
for r in csv.DictReader(open('data/nakayama_turf_corners_2024_2026.csv', encoding='utf-8')):
    if int(r['distance']) >= MIN and int(r['distance']) <= 2500: R[r['date'], r['race_no']].append(r)
races = []
for (d, n), rs in R.items():
    ok = [r for r in rs if r['place'].isdigit() and r['corner']]
    N = len(ok)
    if N < 8: continue
    pos = lambda r, k: (int(r['corner'].split('-')[k]) - 1) / (max(int(r['field']), 2) - 1)
    top = [r for r in ok if int(r['place']) <= 3]; win = [r for r in ok if r['place'] == '1'][0]
    first = [r for r in ok if r['corner'].split('-')[0] == '1'][:1]
    front = [r for r in ok if int(r['corner'].split('-')[0]) <= 3]
    back = [r for r in ok if pos(r, 0) > .5]
    f3 = min(float(r['f_time']) for r in ok if r['f_time'])
    races.append(dict(day=d, c=float(rs[0]['cushion']), going=rs[0]['going'], dist=int(rs[0]['distance']),
        逃げ馬の勝率=100 * any(r['place'] == '1' for r in first), 逃げ馬の複勝率=100 * any(int(r['place']) <= 3 for r in first),
        先行3頭以内の勝ち=100 * (int(win['corner'].split('-')[0]) <= 3), 後方半分からの勝ち=100 * (pos(win, 0) > .5),
        三着内に占める先行=100 * np.mean([int(r['corner'].split('-')[0]) <= 3 for r in top]),
        三着内に占める後方半分=100 * np.mean([pos(r, 0) > .5 for r in top]),
        勝ち馬の最終角4番手以内=100 * (int(win['corner'].split('-')[-1]) <= 4),
        三着内の平均位置_最初の角=100 * np.mean([pos(r, 0) for r in top]), 三着内の平均位置_最終角=100 * np.mean([pos(r, -1) for r in top]),
        三着内に占める1から3枠=100 * np.mean([int(r['waku']) <= 3 for r in top]), 三着内に占める7から8枠=100 * np.mean([int(r['waku']) >= 7 for r in top]),
        最速上がり秒=f3, 勝ち時計=sec(win['time'])))
for k in ('最速上がり秒', '勝ち時計'):  # 距離の平均との差
    for D in {x['dist'] for x in races}:
        m = np.mean([x[k] for x in races if x['dist'] == D])
        for x in races:
            if x['dist'] == D: x[k + '_距離平均との差'] = x[k] - m
    for x in races: del x[k]
B = [('軟 8.5以下', lambda c: c <= 8.5), ('中 8.6-9.5', lambda c: 8.5 < c <= 9.5), ('硬 9.6以上', lambda c: c > 9.5)]
days = sorted({x['day'] for x in races}); byday = {d: [x for x in races if x['day'] == d] for d in days}
G = [[d for d in days if f(byday[d][0]['c'])] for _, f in B]
print(f'芝{MIN}-2500m, 8頭以上: {len(races)}レース {len(days)}日 /', ' '.join(f'{n}:{sum(len(byday[d]) for d in g)}レース{len(g)}日' for (n, _), g in zip(B, G)))
print('項目 | 軟 | 中 | 硬 | 軟-硬 [95%区間] | クッション1あたりの傾き [95%区間]')
idx = [rng.integers(0, len(days), len(days)) for _ in range(2000)]
c1 = np.array([[len(byday[d]), len(byday[d]) * byday[d][0]['c'], len(byday[d]) * byday[d][0]['c'] ** 2] for d in days])
for k in [k for k in races[0] if k not in ('day', 'c', 'going', 'dist')]:
    s = np.array([sum(x[k] for x in byday[d]) for d in days]); n = c1[:, 0]; cv = np.array([byday[d][0]['c'] for d in days])
    def sl(i): 
        W, X, XX, Y, XY = n[i].sum(), c1[i, 1].sum(), c1[i, 2].sum(), s[i].sum(), (s[i] * cv[i]).sum()
        return (W * XY - X * Y) / (W * XX - X * X)
    mk = [np.array([days.index(d) for d in g]) for g in G]; mean = lambda i: s[i].sum() / n[i].sum()
    bd = [mean(rng.choice(mk[0], len(mk[0]))) - mean(rng.choice(mk[2], len(mk[2]))) for _ in range(2000)]
    bs = [sl(i) for i in idx]; q = lambda a: '[%.1f, %.1f]' % tuple(np.percentile(a, [2.5, 97.5]))
    print(k, '|', ' | '.join('%.1f' % mean(m) for m in mk), '| %+.1f' % (mean(mk[0]) - mean(mk[2])), q(bd), '| %+.2f' % sl(np.arange(len(days))), q(bs))
print('馬場発表別:'); 
for g in ('良', '稍重', '重', '不良'):
    z = [x for x in races if x['going'] == g]
    if z: print(g, len(z), 'レース', {k: round(float(np.mean([x[k] for x in z])), 1) for k in ('逃げ馬の複勝率', '三着内に占める先行', '三着内に占める後方半分', '勝ち時計_距離平均との差', '最速上がり秒_距離平均との差')})
y = [x for x in races if 7.7 <= x['c'] <= 8.6]
print('今回に近い 7.7-8.6:', len(y), 'レース', len({x['day'] for x in y}), '日', {k: round(float(np.mean([x[k] for x in y])), 1) for k in y[0] if k not in ('day', 'c', 'going', 'dist')})
