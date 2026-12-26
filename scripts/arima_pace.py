"""過去10年の有馬記念のラップ(先頭の馬の200mごとの時計)と上位3頭の通過順位。使い方: python3 -I scripts/arima_pace.py → data/arima_pace_2016_2025.csv と表"""
import re, html, csv, glob, os
import numpy as np
rides = {}
for r in csv.DictReader(open('data/arima_rides_2016_2025.csv', encoding='utf-8')): rides[r['year'], r['num']] = r
def order(s):   # 並走(カッコ内)は同じ順位
    s = re.sub(r'[\s*]', '', s); out = {}; n = 0
    for g in re.findall(r'\([\d,]+\)|\d+', s):
        v = re.findall(r'\d+', g)
        for x in v: out[x] = n + 1
        n += len(v)
    return out
R = []; bad = 0
for f in sorted(glob.glob('data/jra/a/20*.raw')):
    y = os.path.basename(f)[:4]; b = open(f, 'rb').read(); t = b.decode('utf-8', 'replace') if b'utf-8' in b[:1500].lower() else b.decode('cp932', 'replace')
    c = re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', ' ', t))); i = c.find('ハロンタイム'); c0 = c[:i]; c = c[i:]
    lap = [float(x) for x in re.findall(r'\d+\.\d', c[:c.find('上り')])]; assert len(lap) == 13, y
    co = [order(re.search(p, c)[1]) for p in (r' 1コーナー (.*?) 2コーナー', r' 2コーナー (.*?) 3コーナー', r'3コーナー\(2周目\) (.*?) 4コーナー', r'4コーナー\(2周目\) (.*?) 払戻金')]
    top = sorted((int(r['place']), n) for (yy, n), r in rides.items() if yy == y and r['place'] in ('1', '2', '3'))
    for (yy, n), r in rides.items():   # 2018年以降は馬ごとの公式の通過順位を優先(並走の数え方が違うだけ)
        if yy == y and r['corner']:
            for o, x in zip(co, r['corner'].split('-')): bad += o.get(n) != int(x); o[n] = int(x)
    n = len(co[0]); g = re.search(r'芝\s*[：:]?\s*(良|稍重|重|不良)', c0)[1]
    R.append(dict(year=y, going=g, field=n, lap=lap, total=sum(lap), t500=sum(lap[:3]), t1100=sum(lap[:6]), mid=sum(lap[6:10]), l3=sum(lap[10:]), top=[(p, m, rides[y, m]['horse'], [o.get(m) for o in co]) for p, m in top]))
print('並走の数え方の違いで公式に合わせた数', bad)
w = csv.writer(open('data/arima_pace_2016_2025.csv', 'w', newline='', encoding='utf-8')); w.writerow(['year', 'going', 'field'] + ['lap_100m'] + [f'lap_{100+200*k}m' for k in range(1, 13)] + ['time', 'first_500m', 'first_1100m', 'mid_800m', 'last_600m'] + [f'p{k}_{x}' for k in (1, 2, 3) for x in ('num', 'horse', 'corners')])
for r in R: w.writerow([r['year'], r['going'], r['field'], *r['lap'], *(round(r[k], 1) for k in ('total', 't500', 't1100', 'mid', 'l3'))] + [x for p in r['top'] for x in (p[1], p[2], '-'.join(map(str, p[3])))])
ms = lambda s: f'{int(s//60)}:{s%60:04.1f}'
for r in R: print(r['year'], r['going'], r['field'], ms(r['total']), f"500m {r['t500']:.1f} 1100m {ms(r['t1100'])} 中800 {r['mid']:.1f} 後600 {r['l3']:.1f}", '|', ' / '.join(f"{p[1]}{p[2]} {'-'.join(map(str,p[3]))}" for p in r['top']))
print('平均', ' '.join(f'{x:.2f}' for x in np.mean([r['lap'] for r in R], 0)), [ms(np.mean([r[k] for r in R])) for k in ('total', 't1100', 'mid', 'l3')])
print('累計(平均)', [ms(x) for x in np.cumsum(np.mean([r['lap'] for r in R], 0))])
a = np.array([r['t1100'] for r in R]); rk = lambda v: np.array([np.mean(np.array(v) < x) + np.mean(np.array(v) == x) / 2 for x in v])
for nm, v in (('勝ち馬の4角順位', [r['top'][0][3][3] for r in R]), ('3着内の4角平均', [np.mean([p[3][3] for p in r['top']]) for r in R]), ('後600m', [r['l3'] for r in R]), ('勝ち時計', [r['total'] for r in R])): print('前半1100mとの順位相関', nm, round(float(np.corrcoef(rk(a), rk(v))[0, 1]), 2))
print('4角4番手以内: 勝ち馬', sum(r['top'][0][3][3] <= 4 for r in R), '3着内', sum(p[3][3] <= 4 for r in R for p in r['top']), '/30 ; 4角10番手以下で3着内', [(r['year'], p[1]) for r in R for p in r['top'] if p[3][3] >= 10])
