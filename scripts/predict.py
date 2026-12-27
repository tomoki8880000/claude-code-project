"""どの競馬場でも使える予想プログラム（中央・地方。ばんえいは対象外）。オッズ・人気は読み込まない。
使い方:
  予想する    python3 scripts/predict.py 過去成績.csv --card 出馬表.csv --date 20270110 --venue 大井 --distance 1600 --going 良 --cls B1
  検証だけ    python3 scripts/predict.py 過去成績.csv
過去成績.csv の列: date,venue,race_no,distance,going,cls,place,horse,num,corner,time,f_time,jockey,age  （1行1頭。corner=3-3-2-1, time=1:41.2。無い値は空欄）
出馬表.csv の列  : num,horse,jockey,age
・クラス(cls)は記号のままでよい(A1, C3など)。格の差は、同じ馬がどのクラスでどれだけ負けたかから計算する。数字だけなら競馬場をまたいで同じ格とみなす
・重みはすべて渡したデータから推定する。古い8割で学習→新しい2割で検証し、役に立つと確かめられないときは割合を出さない
"""
import csv, sys, argparse, itertools, numpy as np
from collections import defaultdict
F = ['力(近4走平均)', '近4走で一番良い成績', '前走の成績', '前走の上がり順位', '最後の伸び', '前の位置', '同じ競馬場', '同じ距離帯', '湿った馬場', '騎手', '騎手とのコンビ', '枠', '3-4歳', '初出走']
OPEN = {'良'}; MIN_RUN = 3
def sec(s):
    try: return sum(float(x) * 60 ** i for i, x in enumerate(reversed(s.replace('.', ':', s.count('.') - 1).split(':'))))
    except ValueError: return np.nan
def num(s, d=np.nan):
    try: return float(s)
    except (TypeError, ValueError): return d
def load(path):
    R = defaultdict(list)
    for r in csv.DictReader(open(path, encoding='utf-8-sig')):
        if r['place'].isdigit(): R[r['date'].replace('-', '').replace('/', ''), r['venue'], int(r['race_no'])].append(r)
    I = {}
    for k in sorted(R):
        v = R[k]; n = len(v); t = np.array([sec(r['time']) for r in v]); D = num(v[0]['distance'])
        if n < 5 or np.isnan(t).all() or not D: continue
        pl = np.array([int(r['place']) for r in v]); f = np.array([num(r['f_time']) for r in v]); c = [[int(x) for x in r['corner'].split('-') if x.isdigit()] for r in v]; c1 = np.array([x[0] if x else np.nan for x in c]); c4 = np.array([x[-1] if x else np.nan for x in c]); d = n - 1
        c0 = v[0]['cls'].strip(); m = np.where(np.isnan(t), 3, np.minimum((t - np.nanmin(t)) * 2000 / D, 3)); fr = np.where(np.isnan(f), 0, .5 - np.argsort(np.argsort(np.nan_to_num(f, nan=999))) / d)
        I[k] = dict(k=k, D=D, wet=v[0]['going'].strip() not in OPEN, cls=c0 if num(c0, None) is not None else k[1] + '|' + c0, pl=pl, m=m, fr=fr, gain=np.nan_to_num((c4 - pl) / d), pos=np.nan_to_num(.5 - (c1 - 1) / d), h=[r['horse'].strip() for r in v], j=[r['jockey'].replace(' ', '').replace('　', '') for r in v], a=[r['age'] for r in v], g=np.array([num(r['num'], 1) for r in v]))
    return I
def levels(I, last):   # クラスの格: 着差 = 格[クラス] − 馬の力 (同じ馬どうしの比較)
    C = {}; H = {}; ci, hi, y = [], [], []
    for k, i in I.items():
        if k[0] >= last: continue
        for h, m in zip(i['h'], i['m']): ci.append(C.setdefault(i['cls'], len(C))); hi.append(H.setdefault(h, len(H))); y.append(m)
    ci, hi, y = map(np.array, (ci, hi, y)); L = np.zeros(len(C)); nc, nh = np.bincount(ci), np.bincount(hi); mu = y.mean()
    for _ in range(200):
        a = np.bincount(hi, L[ci] + mu - y) / (nh + 1); N = np.bincount(ci, y - mu + a[hi]) / (nc + 5); N -= N[ci].mean()
        if abs(N - L).max() < 1e-4: break
        L = N
    return {c: L[x] for c, x in C.items()}
def feats(P, J, h, j, venue, D, wet, gate, age, base):
    p = P.get(h, []); t, n = J.get(j, (0, 0)); tail = [(t + 40 * base) / (n + 40) - base, 0, gate, float(age[-1:] in '34' and age != ''), float(not p)]
    if not p: return [0.] * 9 + tail
    q = p[-4:]; pf = [x[0] for x in q]; M = np.mean([x[0] for x in p]); res = lambda s: sum(x[0] - M for x in s) / (len(s) + 2); cb = [x[7] for x in p if x[6] == j]; tail[1] = (sum(cb) + 2 * base) / (len(cb) + 2) - base; vn = [x[7] for x in p if x[4] == venue]
    return [np.mean(pf), max(pf), pf[-1], q[-1][1], np.mean([x[2] for x in q]), np.mean([x[3] for x in q]), (sum(vn) + 2 * base) / (len(vn) + 2) - base, res([x for x in p if abs(x[5] - D) <= 200]), res([x for x in p if x[8]]) * wet] + tail
def build(I, L):
    P, J, S = defaultdict(list), {}, []; base = np.mean(np.concatenate([i['pl'] <= 3 for i in I.values()]))
    for k, i in I.items():
        g = (i['g'] - 1) / max(i['g'].max() - 1, 1); S.append(dict(k=k, day=k[0], pl=i['pl'], x=np.array([feats(P, J, h, j, k[1], i['D'], i['wet'], g[q], i['a'][q], base) for q, (h, j) in enumerate(zip(i['h'], i['j']))], float), seen=np.mean([len(P[h]) > 0 for h in i['h']]))); lv = L.get(i['cls'], 0.)
        for q, (h, j) in enumerate(zip(i['h'], i['j'])): o = float(i['pl'][q] <= 3); P[h].append((lv - i['m'][q], i['fr'][q], i['gain'][q], i['pos'][q], k[1], i['D'], j, o, i['wet'])); t, n = J.get(j, (0, 0)); J[j] = (t + o, n + 1)
    return S, P, J, base
def stk(ds):
    X, g, r, i = [], [], [], 0
    for q, d in enumerate(ds):
        for p in (1, 2, 3):
            kp = d['pl'] >= p; w = np.where(d['pl'][kp] == p)[0]
            if len(w) != 1 or kp.sum() < 2: continue
            X.append(d['x'][kp] - d['x'][kp][w[0]]); g += [i] * int(kp.sum()); r.append(q); i += 1
    return np.vstack(X), np.array(g), np.array(r)
def fit(ds, lam=3.):
    X, g, r = stk(ds); n = len(r); sd = X.std(0) + 1e-9; Z = X / sd; Z[:, X.std(0) < 1e-9] = 0; b = np.zeros(X.shape[1])
    for _ in range(40):
        e = np.exp(np.clip(Z @ b, -30, 30)); p = e / np.bincount(g, e, n)[g]; m = np.stack([np.bincount(g, p * Z[:, j], n) for j in range(Z.shape[1])], 1); s = np.linalg.solve((Z * p[:, None]).T @ Z - m.T @ m + lam * np.eye(len(b)), Z.T @ p + lam * b); b -= s
        if abs(s).max() < 1e-6: break
    return b / sd * (X.std(0) >= 1e-9)
def ll(ds, b): X, g, r = stk(ds); return np.bincount(r, -np.log(np.bincount(g, np.exp(np.clip(X @ b, -30, 30)), len(r))), len(ds))
def table(u):
    e = np.exp(u - u.max()); S = e.sum(); n = len(e); Q = np.zeros((n,) * 3)
    for i in range(n):
        for j in range(n):
            if i != j: Q[i, j] = e[i] / S * e[j] / (S - e[i]) * e / (S - e[i] - e[j]); Q[i, j, [i, j]] = 0
    return Q
top3 = lambda Q: Q.sum((1, 2)) + Q.sum((0, 2)) + Q.sum((0, 1))
def check(I, share=.8, seed=1):
    days = sorted({k[0] for k in I}); cut = days[min(int(len(days) * share), len(days) - 1)]; S, *_ = build(I, levels(I, cut)); U = [s for s in S if s['seen'] >= .5]; tr, te = [s for s in U if s['day'] < cut], [s for s in U if s['day'] >= cut]
    if len(tr) < 30 or len(te) < 10: return None, len(tr), len(te)
    b = fit(tr); d = ll(te, b) - ll(te, b * 0); dy = np.array([s['day'] for s in te]); u, i = np.unique(dy, return_inverse=True); s, c = np.bincount(i, d), np.bincount(i); rg = np.random.default_rng(seed); z = [(lambda q: s[q].sum() / c[q].sum())(rg.integers(0, len(u), len(u))) for _ in range(500)]
    hit = np.mean([len(set(np.argsort(-top3(table(x['x'] @ b)))[:5]) & set(np.where(x['pl'] <= 3)[0])) >= 3 for x in te]); return dict(gain=d.mean(), lo=np.percentile(z, 2.5), hi=np.percentile(z, 97.5), hit=hit, te=te, b=b), len(tr), len(te)
def main():
    a = argparse.ArgumentParser(); a.add_argument('results'); [a.add_argument('--' + x) for x in ('card', 'date', 'venue', 'distance', 'going', 'cls')]; a = a.parse_args(); I = load(a.results)
    if not I: sys.exit('過去成績を読み取れませんでした。列名と時計の書き方を確認してください')
    print(f'過去成績 {len(I)}レース {min(I)[0]}〜{max(I)[0]}'); c, n1, n2 = check(I); ok = bool(c) and c['lo'] > 0
    if not c: print(f'検証できません: 学習{n1}レース・検証{n2}レースでは足りません')
    else: print(f"検証 学習{n1}→新しい{n2}レース: 当てずっぽうとの差 {c['gain']:+.3f} [{c['lo']:+.3f},{c['hi']:+.3f}] / 1〜3着が上位5頭の中 {c['hit']:.1%} → {'使えます' if ok else '役に立つと確かめられません'}")
    if not a.card: return
    miss = [x for x in ('date', 'venue', 'distance', 'going', 'cls') if not getattr(a, x)]
    if miss: sys.exit('足りない指定: ' + ' '.join('--' + x for x in miss))
    I = {k: v for k, v in I.items() if k[0] < a.date}; key = a.cls if num(a.cls, None) is not None else a.venue + '|' + a.cls; S, P, J, base = build(I, levels(I, a.date)); E = [r for r in csv.DictReader(open(a.card, encoding='utf-8-sig')) if r['num'].strip()]; g = np.array([num(r['num']) for r in E]); g = (g - 1) / max(g.max() - 1, 1); wet = a.going not in OPEN
    X = np.array([feats(P, J, r['horse'].strip(), r['jockey'].replace(' ', '').replace('　', ''), a.venue, num(a.distance), wet, g[q], r['age'], base) for q, r in enumerate(E)], float); nr = [len(P.get(r['horse'].strip(), [])) for r in E]; print('\n測れていない馬(過去成績が%d走未満。順位に入れない):' % MIN_RUN, ' '.join(f"{r['num']} {r['horse']}({n}走)" for r, n in zip(E, nr) if n < MIN_RUN) or 'なし')
    if wet: print('湿った馬場が初めて:', ' '.join(f"{r['num']} {r['horse']}" for r, n in zip(E, nr) if n >= MIN_RUN and not any(x[8] for x in P[r['horse'].strip()])) or 'なし')
    if not ok: sys.exit('\n検証で役に立つと確かめられないため、順位は出しません。過去成績を増やしてください')
    b = fit([s for s in S if s['seen'] >= .5]); K = [q for q, n in enumerate(nr) if n >= MIN_RUN]
    if len(K) < 3: sys.exit('測れる馬が3頭未満のため、順位は出しません')
    Q = table(X[K] @ b); t = top3(Q); C = X[K] * b; C -= C.mean(0); print(f'\n{a.date} {a.venue} {a.distance}m {a.going}  (割合は、測れている{len(K)}頭の中で3着以内に入る見込み)')
    for o in np.argsort(-t): r = E[K[o]]; w = np.argsort(-abs(C[o]))[:3]; print(f"{r['num']:>2} {r['horse']} {t[o]:.0%} (1着{Q[o].sum():.0%}) " + ' '.join(f'{F[j]}{C[o, j]:+.2f}' for j in w))
    U = sum(Q.transpose(p) for p in itertools.permutations(range(3))); print('3頭の組:', ' '.join('-'.join(sorted((E[K[y]]['num'] for y in x), key=int)) + f'({U[x]:.1%})' for x in sorted(itertools.combinations(range(len(K)), 3), key=lambda x: -U[x])[:10]))
if __name__ == '__main__': main()
