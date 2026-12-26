"""JRA全場のクッション値・芝の含水率(4コーナー)を1日1行にする。使い方: python3 scripts/cushion_all_build.py → data/jra_cushion_all.csv"""
import re, glob, os, csv, sys, unicodedata, datetime as dt
V = dict(sapporo='01', hakodate='02', fukushima='03', niigata='04', tokyo='05', nakayama='06', chukyo='07', kyoto='08', hanshin='09', kokura='10'); W = '月火水木金土日'; o = {}
for f in sorted(glob.glob('data/jra/cushion_all/*.txt')):
    v = V[os.path.basename(f).split('_')[0]]; t = unicodedata.normalize('NFKC', open(f, encoding='utf-8').read()); st = days = None; sec = ''; n0 = len(o)
    yr = int(os.path.basename(f).split('_')[1])
    for l in t.splitlines():
        m = re.search(r'第\s*\d+\s*日\s+(\d+)月\s*(\d+)日\s+\S曜日\s+\S+\s+\d+:\d+\s+([\d.]+)(.*)', l)   # 2025年からの様式
        if m:
            z = re.findall(r'\d+\.\d', m[4]); q = o.setdefault((f'{yr}{int(m[1]):02d}{int(m[2]):02d}', v), {}); q['c'] = m[3]
            if len(z) >= 2: q['m'] = z[1]
            continue
        m = re.search(r'\((\d{4})年\s*(\d+)月\s*(\d+)\s*日', l)
        if m: st = dt.date(*map(int, m.groups())); days = None; continue
        d = re.findall(r'([月火水木金土日])曜日', l)
        if d and st: days = d; continue
        x = re.findall(r'\d+\.\d', l)
        if '芝コース含水率' in l: sec = '芝'
        if 'ダート' in l: sec = 'ダ'
        k = 'c' if 'クッション値' in l else 'm' if sec == '芝' and 'コーナー' in l else None
        if k and x and days and st:
            if len(x) != len(days): print('要確認', f, l.strip(), days, file=sys.stderr); continue
            for a, z in zip(days, x): o.setdefault(((st + dt.timedelta((W.index(a) - st.weekday()) % 7)).strftime('%Y%m%d'), v), {})[k] = z
    if len(o) == n0: print('読めず', f, file=sys.stderr)
b = open('data/jra/day/1226/cushion.raw', 'rb').read().decode('cp932'); y = 2026
for nm, v in (('中山', '06'), ('阪神', '09'), ('中京', '07')):
    i = b.find(f'title="{nm}"'); j = b.find('title="', i + 8); seg = b[i:j if j > 0 else None] if i >= 0 else ''
    for m, d, z in re.findall(r'(\d+)月(\d+)日.*?class="cushion">([\d.]+)', seg, re.S): o.setdefault((f'2026{int(m):02d}{int(d):02d}', v), {})['c'] = z
w = csv.writer(open('data/jra_cushion_all.csv', 'w', newline='')); w.writerow(['date', 'venue', 'cushion', 'moisture_4c']); [w.writerow([*k, o[k].get('c', ''), o[k].get('m', '')]) for k in sorted(o) if 'c' in o[k]]; print(len(o))
