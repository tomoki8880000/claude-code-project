"""中山芝のクッション値CSVと、全騎乗の通過順CSVを作る（人気は含めない）。
使い方: python3 scripts/cushion_build.py PDFTXT_DIR RACE_RAW_DIR
  PDFTXT_DIR : data/jra/cushion（JRA「馬場情報アーカイブ」中山のPDFを pdftotext -layout した YYYY_N.txt）
  RACE_RAW_DIR: nakayama_crawl.py が保存したレース結果ページ
12/5以降の2026年5回中山は data/jra/day/1226/cushion.raw から読む。
"""
import re, sys, glob, csv, datetime as dt, unicodedata, html, os
P, R = sys.argv[1], sys.argv[2]
N = lambda s: unicodedata.normalize('NFKC', s)
cu = {}
for f in sorted(glob.glob(P + '/20*.txt')):
    y = int(os.path.basename(f)[:4]); t = N(open(f, encoding='utf-8').read())
    start = None; days = None
    for line in t.splitlines():
        m = re.search(r'第\s*\d+\s*日\s+(\d+)月\s*(\d+)日\s+\S曜日\s+\S+\s+\d+:\d+\s+([\d.]+)', line)
        if m: cu[f'{y}{int(m[1]):02d}{int(m[2]):02d}'] = float(m[3]); continue
        m = re.search(r'\((\d{4})年\s*(\d+)月\s*(\d+)\s*日', line)
        if m: start = dt.date(*map(int, m.groups())); continue
        d = re.findall(r'([月火水木金土日])曜日', line)
        if d and start and len(d) > 1: days = d; continue
        if 'クッション値' in line and start and days:
            v = re.findall(r'\d+\.\d', line)
            if len(v) == len(days):
                w0 = start.weekday()
                for k, x in zip(days, v):
                    off = ('月火水木金土日'.index(k) - w0) % 7
                    cu[(start + dt.timedelta(off)).strftime('%Y%m%d')] = float(x)
            else: print('要確認', f, line, days, file=sys.stderr)
            days = None
b = open('data/jra/day/1226/cushion.raw', 'rb').read().decode('cp932')
b = b[b.find('title="中山"'):b.find('title="阪神"')]
for m, d, v in re.findall(r'(\d+)月(\d+)日.*?class="cushion">([\d.]+)', b, re.S): cu[f'2026{int(m):02d}{int(d):02d}'] = float(v)
cl = lambda s: re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', ' ', s))).strip()
out = []; bad = []
for f in sorted(glob.glob(R + '/pw01sde1006*') + glob.glob('data/jra/day/1226/r*.raw')):
    t = open(f, 'rb').read().decode('cp932', 'replace'); i = t.find('<tbody>')
    if i < 0: bad.append(f); continue
    h = cl(t[t.find('ここから本文'):][:8000])
    if '障害' in h[:600]: continue
    date = re.search(r'(20\d{6})_', os.path.basename(f))[1]
    dist = re.search(r'コース: ([\d,]+) メートル', N(h))[1].replace(',', ''); going = re.search(r'芝 (良|稍重|重|不良)', h)[1]
    rno = re.search(r'レース結果 (\d+)レース', h)[1]
    rows = []
    for r in re.findall(r'(?s)<tr>(.*?)</tr>', t[i:t.find('</tbody>', i)]):
        g = lambda k: cl((re.search(r'(?s)<td class="' + k + r'"[^>]*>(.*?)</td>', r) or [0, ''])[1])
        rows.append([g('place'), re.sub('ブリンカー着用', '', g('horse')).strip(), (re.search(r'alt="枠(\d)', r) or [0, ''])[1], g('num'), '-'.join(re.findall(r'通過順位">(\d+)', r)), g('time'), g('f_time'), re.sub(r'[\s▲△☆★◇]', '', N(g('jockey'))), g('age')])
    for x in rows: out.append([date, rno, dist, going, cu.get(date, ''), len([z for z in rows if z[4]])] + x)
w = csv.writer(open('data/nakayama_cushion_2024_2026.csv', 'w', newline='', encoding='utf-8')); w.writerow(['date', 'cushion'])
rd = {x[0] for x in out}
for d in sorted(rd): w.writerow([d, cu.get(d, '')])
w = csv.writer(open('data/nakayama_turf_corners_2024_2026.csv', 'w', newline='', encoding='utf-8'))
w.writerow(['date', 'race_no', 'distance', 'going', 'cushion', 'field', 'place', 'horse', 'waku', 'num', 'corner', 'time', 'f_time', 'jockey', 'age']); w.writerows(out)
print('days', len(rd), 'no cushion', sorted(d for d in rd if d not in cu), 'races', len({(x[0], x[1]) for x in out}), 'bad', [os.path.basename(x) for x in bad])
