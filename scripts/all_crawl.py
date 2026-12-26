"""JRA全場の平地・芝レース結果を集める（2024年1月〜）。
使い方: python3 scripts/all_crawl.py days RAW MONTH_RAW          … 開催日の一覧を取り、芝レースの一覧 RAW/races.csv を作る
        python3 scripts/all_crawl.py races RAW 最低距離 [NAKAYAMA_RAW] … その距離以上の結果ページを取る（保存済みは再取得しない）
同時3本・各0.4秒あけ。失敗（1000バイト未満）は3回まで取り直す。
"""
import sys, re, os, glob, csv, time, html, subprocess
from concurrent.futures import ThreadPoolExecutor
mode, RAW = sys.argv[1], sys.argv[2]
def get(c, alt=None):
    n = c.replace('/', '_') + '.raw'
    if alt and os.path.exists(f'{alt}/{n}') and os.path.getsize(f'{alt}/{n}') > 1000: return f'{alt}/{n}'
    f = f'{RAW}/{n}'
    for k in range(3):
        if os.path.exists(f) and os.path.getsize(f) > 1000: return f
        subprocess.run(['curl', '-s', '-m', '30', '-A', 'Mozilla/5.0', '-X', 'POST', '--data-urlencode', 'cname=' + c, 'https://www.jra.go.jp/JRADB/accessS.html', '-o', f]); time.sleep(0.4 + k)
    return f if os.path.exists(f) and os.path.getsize(f) > 1000 else None
rd = lambda f: open(f, 'rb').read().decode('cp932', 'replace')
cl = lambda s: re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', ' ', s))).strip()
if mode == 'days':
    days = set()
    for f in glob.glob(sys.argv[3] + '/pw01skl*.raw'): days |= set(re.findall(r"'(pw01srl\d+/[0-9A-F]{2})'", rd(f)))
    days = sorted(d for d in days if re.search(r'(20\d{6})/', d)[1] >= '20240101')
    with ThreadPoolExecutor(3) as ex: fs = list(ex.map(lambda c: get(c, sys.argv[3]), days))
    out = []
    for c, f in zip(days, fs):
        if not f: print('失敗', c); continue
        for row in re.findall(r'(?s)<tr[^>]*>(.*?)</tr>', rd(f)):
            m = re.search(r'(pw01sde\d+/[0-9A-F]{2})', row); g = lambda k: cl((re.search(rf'(?s)<td class="{k}">(.*?)</td>', row) or [0, ''])[1])
            if m and g('course') == '芝' and '障害' not in g('race_name'): out.append([re.search(r'(20\d{6})/', c)[1], m[1], int(re.sub(r'\D', '', g('dist'))), g('race_name')])
    csv.writer(open(RAW + '/races.csv', 'w', newline='', encoding='utf-8')).writerows(out); print('開催日', len(days), '芝レース', len(out))
else:
    R = [r for r in csv.reader(open(RAW + '/races.csv', encoding='utf-8')) if int(r[2]) >= int(sys.argv[3])]; alt = sys.argv[4] if len(sys.argv) > 4 else None
    with ThreadPoolExecutor(3) as ex: fs = list(ex.map(lambda r: get(r[1], alt), R))
    print('対象', len(R), '失敗', sum(f is None for f in fs), 'done')
