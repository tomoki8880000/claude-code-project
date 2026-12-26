"""17章の1着・2着・3着候補から、パターンごとの全組み合わせを作る（オッズ・人気は不使用）。
使い方: python3 scripts/pattern_combos.py > data/pattern_combos.csv
rank_sum は各候補表での順位の合計（小さいほど、3つの着順とも候補の上位）。確率ではない。
"""
import csv, sys
P = {'A': ([1,10,2,8,16], [1,2,10,8,16,13,4,3], [2,8,3,4,9,13,16,7,12]),
     'B': ([8,1,13,3], [8,1,3,13,10,7,5], [7,10,5,3,16,2]),
     'C': ([10,2,1,13,11], [10,2,1,13,11,16,15], [2,11,15,12,16,8,9,14]),
     'D': ([1,4,2,12], [1,4,6,16,12,2,9], [6,4,12,16,9,2,15])}
w = csv.writer(sys.stdout, lineterminator='\n')
w.writerow(['pattern', 'first', 'second', 'third', 'rank_sum'])
for k, (a, b, c) in P.items():
    rows = [(i+j+l+3, i, j, l, x, y, z) for i, x in enumerate(a) for j, y in enumerate(b) for l, z in enumerate(c) if len({x, y, z}) == 3]
    for r in sorted(rows): w.writerow([k, *r[4:], r[0]])
