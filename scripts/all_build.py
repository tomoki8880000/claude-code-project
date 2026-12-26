"""all_crawl.py で集めた結果ページから、全場の芝1800m以上の全馬成績CSVを作る（人気は含めない）。
使い方: python3 scripts/all_build.py OUT RAW [RAW2 ...]
cls: 0新馬・未勝利 1=1勝 2=2勝 3=3勝 4=オープン・L 5=G3 6=G2 7=G1
"""
import sys, re, glob, csv, html, os, unicodedata, collections
N = lambda s: unicodedata.normalize('NFKC', s); cl = lambda s: re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', ' ', s))).strip()
out = []; seen = set(); bad = 0; cc = collections.Counter()
for d in sys.argv[2:]:
    for f in glob.glob(d + '/pw01sde10*.raw'):
        b = os.path.basename(f); m = re.match(r'pw01sde10(\d\d)(\d{4})(\d\d)(\d\d)(\d\d)(\d{8})_', b)
        if b in seen or not m or os.path.getsize(f) < 1000: continue
        seen.add(b); t = open(f, 'rb').read().decode('cp932', 'replace'); i = t.find('<tbody>')
        if i < 0: bad += 1; continue
        raw = t[t.find('ここから本文'):i]; h = N(cl(raw)); D = re.search(r'コース: ([\d,]+) メートル', h); g = re.search(r'芝 (良|稍重|重|不良)', h)
        if not D or not g or '障害' in h[:700]: continue
        D = int(D[1].replace(',', ''))
        if D < 1800: continue
        k = re.search(r'icon_grade_\w*?g([123])\.png', raw)
        c = 8 - int(k[1]) if k else 1 if '1勝クラス' in h else 2 if '2勝クラス' in h else 3 if '3勝クラス' in h else 0 if '未勝利' in h or '新馬' in h else 4; cc[c] += 1
        for r in re.findall(r'(?s)<tr>(.*?)</tr>', t[i:t.find('</tbody>', i)]):
            q = lambda k: cl((re.search(r'(?s)<td class="' + k + r'"[^>]*>(.*?)</td>', r) or [0, ''])[1])
            co = re.findall(r'通過順位">(\d+)', r)
            if q('place').isdigit() and co and q('time'):
                out.append([m[6], m[1], int(m[5]), D, g[1], c, q('place'), re.sub('ブリンカー着用', '', q('horse')).strip(), q('num'), '-'.join(co), q('time'), q('f_time'), re.sub(r'[\s▲△☆★◇]', '', N(q('jockey'))), q('age')])
out.sort(key=lambda r: (r[0], r[1], r[2], int(r[6])))
w = csv.writer(open(sys.argv[1], 'w', newline='', encoding='utf-8')); w.writerow('date venue race_no distance going cls place horse num corner time f_time jockey age'.split()); w.writerows(out)
print('races', sum(cc.values()), 'rows', len(out), 'bad', bad, dict(sorted(cc.items())))
