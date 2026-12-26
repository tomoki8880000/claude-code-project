"""点数表の各項目の重みを、中山芝の過去レースからまとめて推定する（条件付きロジット、人気は不使用）。
使い方: python3 scripts/all_weights.py [最低距離=1800] [反復=300]
特徴量はすべて「そのレースより前」の中山芝の成績だけで作る（2024年1〜2月は助走で除外）。
  力    : 近4走の勝ち馬との差の平均(秒, 上限3)            … ②
  コース: 中山芝の3着内率(縮約, 全走)                      … ①
  前    : 近4走の4コーナー4番手以内の割合                   … ③
  前×軟 : 上と同じ × クッション値8.5以下                    … ⑪
  枠    : 馬番の相対位置 0(最内)〜1(大外)                   … ④
  道悪  : 稍重〜不良の3着内率(縮約) × 今回が稍重〜不良       … ⑤
  コンビ: 同じ騎手とのこれまでの3着内率(縮約)               … ⑥
  騎手  : 騎手の中山芝の3着内率(縮約)                       … 騎手の力(⑥⑨の代わり)
  騎手枠: 騎手の内/中/外別3着内率 − その騎手の平均(縮約)     … ⑩
  若さ  : 3〜4歳                                           … 補正
"""
import csv, sys, re, html, numpy as np
from collections import defaultdict
MIN = int(sys.argv[1]) if len(sys.argv) > 1 else 1800; NB = int(sys.argv[2]) if len(sys.argv) > 2 else 300
rng = np.random.default_rng(5); RT = 9.0; PT = 5 / RT   # 1点 = Rt5 = 0.55秒 (25章)
BASE = .22; sh = lambda t, n, k: (t + BASE * k) / (n + k) - BASE
F = ['力', '初', 'コース', '前', '前×軟', '枠', '道悪', 'コンビ', '騎手', '騎手枠', '若さ']
sec = lambda s: sum(float(x) * 60 ** i for i, x in enumerate(reversed(s.split(':'))))
zone = lambda w: 0 if w <= 3 else 1 if w <= 6 else 2
R = defaultdict(list)
for r in csv.DictReader(open('data/nakayama_turf_corners_2024_2026.csv', encoding='utf-8')): R[r['date'], int(r['race_no'])].append(r)
H = defaultdict(list); Jk = defaultdict(lambda: [0, 0]); Jz = defaultdict(lambda: [0, 0]); Cb = defaultdict(lambda: [0, 0]); Wt = defaultdict(lambda: [0, 0]); Co = defaultdict(lambda: [0, 0])
def jz(j, z):
    base = (Jk[j][0] + BASE * 40) / (Jk[j][1] + 40); t, n = Jz[j, z]; return (t + base * 40) / (n + 40) - base
D = []
for k in sorted(R):
    ok = [r for r in R[k] if r['place'].isdigit() and r['corner'] and r['time']]
    w = min(sec(r['time']) for r in ok); X = []; soft = float(ok[0]['cushion']) <= 8.5; wet = ok[0]['going'] != '良'; f = max(int(r['num']) for r in ok)
    for r in ok:
        h, j, z = r['horse'], r['jockey'], zone(int(r['waku'])); p = H[h][-4:]
        s = np.mean([x[0] for x in p]) if p else 0
        X.append([np.mean([x[1] for x in p]) if p else 0, 0. if p else 1., sh(*Co[h], 2), s, s * soft, (int(r['num']) - 1) / max(f - 1, 1),
                  sh(*Wt[h], 2) * wet, sh(*Cb[h, j], 2), sh(*Jk[j], 40), jz(j, z), float(r['age'][-1] in '34')])
    D.append(dict(day=k[0], dist=int(ok[0]['distance']), X=np.array(X, float), pl=np.array([int(r['place']) for r in ok]), n=len(ok)))
    for r in ok:
        h, j, z, t = r['horse'], r['jockey'], zone(int(r['waku'])), int(int(r['place']) <= 3)
        H[h].append((int(r['corner'].split('-')[-1]) <= 4, min(sec(r['time']) - w, 3.)))
        for d in [Co[h], Jk[j], Jz[j, z], Cb[h, j]] + ([Wt[h]] if wet else []): d[0] += t; d[1] += 1
ds = [d for d in D if MIN <= d['dist'] <= 2500 and d['n'] >= 8 and d['day'] >= '20240301']
def prep(ds, top):
    X, g, day, i = [], [], [], 0
    for d in ds:
        for p in range(1, top + 1):
            keep = d['pl'] >= p; win = np.where(d['pl'][keep] == p)[0]
            if len(win) != 1 or keep.sum() < 2: continue
            xx = d['X'][keep]; X.append(xx - xx[win[0]]); g += [i] * len(xx); day.append(d['day']); i += 1
    return np.vstack(X), np.array(g), np.array(day)
SD = np.vstack([d['X'] - d['X'].mean(0) for d in ds]).std(0)
def fit(X, g, n, wt=None, lam=1.0):
    """lam: 標準化した係数への弱いリッジ(まれな項目の暴れ止め)"""
    Z = X / SD; b = np.zeros(Z.shape[1]); wt = np.ones(n) if wt is None else wt
    for _ in range(40):
        e = np.exp(np.clip(Z @ b, -30, 30)); p = e / np.bincount(g, e, n)[g]; w = wt[g] * p
        M = np.stack([np.bincount(g, p * Z[:, j], n) for j in range(Z.shape[1])], 1)
        st = np.linalg.solve((Z * w[:, None]).T @ Z - (M * wt[:, None]).T @ M + lam * np.eye(len(b)), Z.T @ w + lam * b); b -= st
        if abs(st).max() < 1e-7: break
    return b / SD
def ll(ds, b, top=3):
    X, g, day = prep(ds, top); e = X @ b; return -np.log(np.bincount(g, np.exp(e), len(day))).mean()
# ---- 今年の16頭 ----
t = open('data/jra/arima_denma.raw', 'rb').read().decode('cp932', 'replace')
cl = lambda s: re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', ' ', s))).strip(); Rt = {}
for row in re.findall(r'(?s)<tr[^>]*>(.*?)</tr>', t):
    if not re.search(r'<td class="num"', row): continue
    n = int(cl(re.search(r'(?s)<td class="num"[^>]*>(.*?)</td>', row)[1])); v = []
    for p in re.findall(r'(?s)<td class="past[^"]*"[^>]*>(.*?)</td>', row):
        m = re.search(r'\d:\d\d\.\d (?:良|稍重|重|不良) (\d{1,3}) (?:計不|\d{3} kg|\S)', cl(re.sub(r'(?s)<div class="corner_list">.*?</div>', '', p)))
        if m and int(m[1]) <= 135: v.append(int(m[1]))
    Rt[n] = v
top = 124; NAME = {1:'クロワデュノール',2:'ダノンデサイル',3:'エコロディノス',4:'アドマイヤテラ',5:'ファミリータイム',6:'ヴェルテンベルク',7:'コスモキュランダ',8:'メイショウタバル',9:'スティンガーグラス',10:'マスカレードボール',11:'レガレイラ',12:'ヘデントール',13:'ロブチェン',14:'ジュウリョクピエロ',15:'バステール',16:'ゴリアット'}
C4 = {1:[3,6,3,3],2:[13,16,9,7],3:[2,2,13,3],4:[2,10,3],5:[4,12,7,8],6:[15,7,12],7:[1,3,10,1],8:[2,2,1],9:[17,1,8,8],10:[5,14],11:[10,3,9,12],12:[11,17,8,11],13:[5,4,8,1],14:[16,14,9,4],15:[12,15,2,17],16:[9,1,7,6]}
NK = {1:(2,2),2:(4,4),4:(0,1),6:(0,2),7:(7,11),8:(0,2),9:(3,5),10:(1,2),11:(3,6),12:(2,2),13:(2,2),15:(1,3)}       # 情報ファイル1章 (3着内,走)
WT = {1:(2,3),2:(1,2),3:(2,2),4:(4,6),5:(2,5),6:(1,4),7:(1,4),8:(4,6),9:(2,3),11:(0,4),12:(1,2),13:(1,1),14:(0,1),15:(0,1),16:(4,6)}  # 5章
CB = {1:(0,2),2:(7,8),3:(1,1),5:(1,1),6:(0,1),7:(2,10),8:(3,8),10:(3,6),11:(1,1),13:(6,7),14:(4,6),15:(3,5),16:(9,14)}       # 6章
JO = {1:'C.デムーロ',2:'戸崎圭太',3:'田口貫太',4:'岩田康誠',5:'菅原明良',6:'横山典弘',7:'丹内祐次',8:'武豊',9:'T.マーカンド',10:'C.ルメール',11:'岩田望来',12:'A.プーシャン',13:'松山弘平',14:'今村聖奈',15:'川田将雅',16:'C.スミヨン'}
YG = {1, 3, 10, 13, 14, 15}
def now(soft, wet):
    o = []
    for h in range(1, 17):
        a = np.mean([min((top - r) / RT, 3.) for r in Rt[h]]); s = np.mean([x <= 4 for x in C4[h]]); j = JO[h]
        o.append([a, 0, sh(*NK.get(h, (0, 0)), 2), s, s * soft, (h - 1) / 15, sh(*WT.get(h, (0, 0)), 2) * wet, sh(*CB.get(h, (0, 0)), 2), sh(*Jk[j], 40), jz(j, zone((h + 1) // 2)), float(h in YG)])
    return np.array(o)
if __name__ == '__main__':
    print(f'{MIN}-2500m {len(ds)}レース 延べ{sum(d["n"] for d in ds)}頭 / 稍重以上 {sum(1 for d in ds if any(r["going"]!="良" for r in R[[k for k in R if k[0]==d["day"]][0]]))} (日単位)')
    print('Rt', Rt)
    days = np.array(sorted({d['day'] for d in ds}))
    for tp in (1, 3):
        X, g, day = prep(ds, tp); n = len(day); b = fit(X, g, n); di = np.searchsorted(days, day)
        B = np.array([fit(X, g, n, np.bincount(rng.integers(0, len(days), len(days)), minlength=len(days))[di].astype(float)) for _ in range(NB)])
        u = PT * -b[0]
        print(f"\n[{'1着' if tp==1 else '1〜3着'}] 1点={u:.2f}対数オッズ")
        for i, f in enumerate(F):
            lo, hi = np.percentile(B[:, i], [2.5, 97.5]); rg = now(1, 1)[:, i]; sp = rg.max() - rg.min()
            print(f"  {f:6s} 係数{b[i]:+.2f} [{lo:+.2f},{hi:+.2f}] {'*' if lo*hi>0 else ' '} 今年16頭での最大差 {abs(b[i])*sp/u:.1f}点  標準化 {b[i]*SD[i]:+.2f}")
        tr = [d for d in ds if d['day'] < '20260101']; te = [d for d in ds if d['day'] >= '20260101']
        Xt, gt, dt = prep(tr, tp); bt = fit(Xt, gt, len(dt)); only = np.zeros(len(F)); only[:2] = fit(Xt[:, :], gt, len(dt))[:2]
        print(f"  検証 2026年{len(te)}レース 1選択あたり対数尤度: 全項目 {ll(te,bt,tp):.3f} / 差なし {ll(te,bt*0,tp):.3f} / 力のみ {ll(te,only,tp):.3f}")
        for lab, so, we in (('軟・稍重〜重', 1, 1), ('8.6以上・稍重', 0, 1), ('良', 0, 0)):
            N = now(so, we); s = N @ b; P = np.exp(s) / np.exp(s).sum(); o = np.argsort(-s); Bs = N @ B.T; rk = (-Bs).argsort(0).argsort(0) + 1
            print('  ', lab, ' '.join(f"{i+1}({(s[i]-s.max())/u:+.1f}|{np.percentile(rk[i],10):.0f}-{np.percentile(rk[i],90):.0f})" for i in o))
