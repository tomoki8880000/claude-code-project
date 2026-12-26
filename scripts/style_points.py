"""style_weight.py の推定(対数オッズ)を、点数表の「点」に換算して順位を出す（人気は不使用）。
換算: ②Rtは5ポンド刻みで1点 → Rt5の差が何秒差に当たるかを今年の出走馬の過去走から推定 → 秒差の係数で対数オッズに直す。
"""
import re, html, sys, io, contextlib, numpy as np
from collections import defaultdict
sys.path.insert(0, 'scripts'); sys.argv = ['x']
with contextlib.redirect_stdout(io.StringIO()): import style_weight as W, rank_cushion as K
t = open('data/jra/arima_denma.raw', 'rb').read().decode('cp932', 'replace')
cl = lambda s: re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', ' ', s))).strip()
Q = defaultdict(dict)
for row in re.findall(r'(?s)<tr[^>]*>(.*?)</tr>', t):
    if not re.search(r'<td class="num"', row): continue
    n = cl(re.search(r'(?s)<td class="num"[^>]*>(.*?)</td>', row)[1])
    for p in re.findall(r'(?s)<td class="past[^"]*"[^>]*>(.*?)</td>', row):
        s = cl(re.sub(r'(?s)<div class="corner_list">.*?</div>', '', p))
        m = re.match(r'(\S+日) \S+ (\S+) (\d+) 着.*? \d:\d\d\.\d (?:良|稍重|重|不良) (\d{2,3}) .*\(([\d.]+)\)', s)
        if m and float(m[5]) <= 3: Q[m[1], m[2]][n] = (int(m[4]), 0. if m[3] == '1' else float(m[5]))
x, y = [], []
for v in Q.values():
    if len(v) > 1:
        a = np.array(list(v.values())); a = a - a.mean(0); x += list(a[:, 1]); y += list(a[:, 0])
x, y = np.array(x), np.array(y); rt = -(x @ y) / (x @ x)
print(f'1秒差 = Rt {rt:.1f} (同じレースに出た馬どうし {len(x)}走, 相関 {np.corrcoef(x, y)[0, 1]:.2f}) → ②の1点(Rt5) = {5/rt:.2f}秒')
rng = np.random.default_rng(3)
def boot(MIN, top, nb=1000):
    ds = [d for d in W.D if MIN <= d['dist'] <= 2500 and d['n'] >= 8 and d['day'] >= '20240301']
    days = sorted({d['day'] for d in ds}); ds.sort(key=lambda d: d['day'])
    P = [W.prep([d for d in ds if d['day'] == k], 'soft', top)[2] for k in days]; ix = np.repeat(np.arange(len(days)), P)
    X, g, n = W.prep(ds, 'soft', top); f = lambda b: (b[3] / (-b[1] * 5 / rt), b[0] / (-b[1] * 5 / rt))
    c = f(W.fit(X, g, n)); B = np.array([f(W.fit(X, g, n, np.bincount(rng.integers(0, len(days), len(days)), minlength=len(days))[ix].astype(float), 1e-2)) for _ in range(nb)])
    return c, B
for MIN, top in ((1800, 1), (0, 1), (1800, 3), (0, 3)):
    c, B = boot(MIN, top); k = B[:, 0]
    print(f"{MIN}m〜 {'1着' if top==1 else '1〜3着'}: 軟での上乗せ {c[0]:+.1f}点 [{np.percentile(k,2.5):+.1f}, {np.percentile(k,97.5):+.1f}] / 馬場によらない分 {c[1]:+.1f}点 [{np.percentile(B[:,1],2.5):+.1f}, {np.percentile(B[:,1],97.5):+.1f}] / 上乗せ>0 {100*np.mean(k>0):.0f}% , 3点以上 {100*np.mean(k>=3):.0f}%")
    if (MIN, top) == (1800, 1): best = (c[0], *np.percentile(k, [2.5, 97.5]))
for lab, w in (('0点', 0), ('下限', best[1]), ('中央', best[0]), ('上限', best[2])):
    T = {h: K.A[h] + w * K.r[h] for h in K.A}; print(f'{lab} {w:.2f}:', ' '.join(f'{h}({T[h]:.1f})' for h in sorted(T, key=lambda h: (round(T[h], 6), K.ka(h)), reverse=True)))
