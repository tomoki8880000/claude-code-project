"""29章の割合から、パターンごとの組み合わせ表を作る（人気は不使用）。使い方: python3 scripts/combo_tables.py → data/pattern_trios_late.csv と表"""
import csv
from collections import defaultdict
S = defaultdict(lambda: defaultdict(lambda: [0, 0])); U = defaultdict(lambda: defaultdict(lambda: [0, 0]))
for r in csv.DictReader(open('data/pattern_combos_late.csv', encoding='utf-8')):
    k = tuple(int(r[x]) for x in ('first', 'second', 'third')); j = r['jockey'] == 'signal'; p = float(r['prob'])
    S[r['pattern']][k][j] = p; U[r['pattern']][tuple(sorted(k))][j] += p
av = lambda v: sum(v) / 2; T = {p: sorted(S[p], key=lambda k: -av(S[p][k])) for p in 'ABCD'}; V = {p: sorted(U[p], key=lambda k: -av(U[p][k])) for p in 'ABCD'}
w = csv.writer(open('data/pattern_trios_late.csv', 'w', newline='', encoding='utf-8')); w.writerow(['pattern', 'rank', 'trio', 'prob_skill', 'prob_signal', 'prob_mean'])
for p in 'ABCD':
    assert abs(sum(av(v) for v in S[p].values()) - 1) < .01 and len(V[p]) == 560
    for i, k in enumerate(V[p]): w.writerow([p, i + 1, '-'.join(map(str, k)), *(round(x, 5) for x in U[p][k]), round(av(U[p][k]), 5)])
f = lambda k: '-'.join(map(str, k))
print('### 30-1. 着順を問わない3頭の組み合わせ（上位10）\n\n| 順 | A 湿った馬場 | B 前残り | C 良馬場 | D 前崩れ |\n|---|---|---|---|---|')
for i in range(10): print(f'| {i+1} | ' + ' | '.join(f'{f(V[p][i])}（{100*av(U[p][V[p][i]]):.1f}%）' for p in 'ABCD') + ' |')
print('\n上位10通りの合計：' + '、'.join(f'{p} {100*sum(av(U[p][k]) for k in V[p][:10]):.0f}%' for p in 'ABCD'))
print('\n### 30-2. 着順つきの組み合わせ（1着-2着-3着、上位10）\n\n| 順 | A 湿った馬場 | B 前残り | C 良馬場 | D 前崩れ |\n|---|---|---|---|---|')
for i in range(10): print(f'| {i+1} | ' + ' | '.join(f'{f(T[p][i])}（{100*av(S[p][T[p][i]]):.2f}%）' for p in 'ABCD') + ' |')
n = {k: [V[p].index(k) + 1 for p in 'ABCD'] for k in V['A']}; b = sorted((k for k in n if sum(x <= 20 for x in n[k]) >= 3), key=lambda k: -sum(av(U[p][k]) for p in 'ABCD'))
print('\n### 30-3. 複数のパターンで上位に残る3頭（着順を問わず、3パターン以上で560通り中20位以内）\n\n| 組み合わせ | A | B | C | D |\n|---|---|---|---|---|')
for k in b: print(f'| {f(k)} | ' + ' | '.join(f'{x}位' for x in n[k]) + ' |')
print('\n### 30-4. 騎手の扱い別の最上位3通り（着順を問わない）\n\n| パターン | 騎手の腕だけを数える | 騎手を手がかりに数える |\n|---|---|---|')
for p in 'ABCD': print(f'| {p} | ' + ' | '.join('、'.join(f'{f(k)}（{100*U[p][k][j]:.1f}%）' for k in sorted(U[p], key=lambda k: -U[p][k][j])[:3]) for j in (0, 1)) + ' |')
