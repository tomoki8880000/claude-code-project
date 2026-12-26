"""中山芝の全騎乗CSVから、騎手ごと・枠ごとの成績を集計する（人気は使わない）。
使い方: python3 scripts/jockey_gate_stats.py data/nakayama_turf_rides_2024_2026.csv [最低距離]
"""
import csv, sys
from collections import defaultdict
rows = list(csv.DictReader(open(sys.argv[1], encoding='utf-8')))
mind = int(sys.argv[2]) if len(sys.argv) > 2 else 0
rows = [r for r in rows if r['place'].isdigit() and r['waku'].isdigit() and r['distance'].isdigit() and int(r['distance']) >= mind]
TODAY = [(1,'C.デムーロ',1),(2,'戸崎圭太',1),(3,'田口貫太',2),(4,'岩田康誠',2),(5,'菅原明良',3),(6,'横山典弘',3),(7,'丹内祐次',4),(8,'武豊',4),
         (9,'T.マーカンド',5),(10,'C.ルメール',5),(11,'岩田望来',6),(12,'A.プーシャン',6),(13,'松山弘平',7),(14,'今村聖奈',7),(15,'川田将雅',8),(16,'C.スミヨン',8)]
def rec(rs):
    n=len(rs); w=sum(r['place']=='1' for r in rs); s=sum(r['place']=='2' for r in rs); t=sum(r['place']=='3' for r in rs)
    return n,w,s,t
def fmt(rs):
    n,w,s,t=rec(rs)
    if n==0: return '—'
    return f"{w}-{s}-{t}-{n-w-s-t}（勝{w/n*100:.0f}%・複{(w+s+t)/n*100:.0f}%）"
zone=lambda k:'内(1-3枠)' if k<=3 else ('中(4-6枠)' if k<=6 else '外(7-8枠)')
print(f"対象: 中山芝 {mind}m以上, {len(set((r['date'],r['race_no']) for r in rows))}レース, {len(rows)}騎乗\n")
print('## 全体の枠別（基準）')
for k in range(1,9): print(f"{k}枠: {fmt([r for r in rows if int(r['waku'])==k])}")
for z in ['内(1-3枠)','中(4-6枠)','外(7-8枠)']: print(f"{z}: {fmt([r for r in rows if zone(int(r['waku']))==z])}")
print('\n## 今年の騎手（枠は今回の枠）')
for num,j,wk in TODAY:
    rs=[r for r in rows if r['jockey']==j]
    print(f"\n### {num}番 {j}（今回{wk}枠）  全体: {fmt(rs)}")
    print('  枠別: ' + ' / '.join(f"{k}枠 {fmt([r for r in rs if int(r['waku'])==k])}" for k in range(1,9)))
    print('  ゾーン: ' + ' / '.join(f"{z} {fmt([r for r in rs if zone(int(r['waku']))==z])}" for z in ['内(1-3枠)','中(4-6枠)','外(7-8枠)']))
    print(f"  今回の枠({wk}枠): {fmt([r for r in rs if int(r['waku'])==wk])}  今回のゾーン({zone(wk)}): {fmt([r for r in rs if zone(int(r['waku']))==zone(wk)])}")
