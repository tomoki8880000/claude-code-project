"""結果ページから先頭の馬の200mごとのタイムを取り出す(芝1800m以上)。使い方: python3 -I scripts/laps_build.py OUT RAW [RAW2 ...]"""
import sys, re, glob, csv, html, os
out = {}; bad = []
for d in sys.argv[2:]:
    for f in glob.glob(d + '/pw01sde10*.raw'):
        m = re.match(r'pw01sde10(\d\d)(\d{4})(\d\d)(\d\d)(\d\d)(\d{8})_', os.path.basename(f))
        if not m or os.path.getsize(f) < 1000: continue
        t = open(f, 'rb').read().decode('cp932', 'replace'); c = re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', ' ', t)))
        D = re.search(r'コース[：:] ?([\d,]+) メートル', c); i = c.find('ハロンタイム')
        if not D or i < 0: continue
        D = int(D[1].replace(',', '')); lap = re.findall(r'\d+\.\d', c[i:c.find('上り', i)])
        if D < 1800 or '芝' not in c[:i]: continue
        if len(lap) != (D + 199) // 200: bad.append((m[6], m[1], m[5], D, len(lap))); continue
        out[m[6], m[1], int(m[5])] = [D, '-'.join(lap)]
w = csv.writer(open(sys.argv[1], 'w', newline='', encoding='utf-8')); w.writerow(['date', 'venue', 'race_no', 'distance', 'laps']); [w.writerow([*k, *out[k]]) for k in sorted(out)]
print(len(out), 'ラップ数が合わない', len(bad), bad[:5])
