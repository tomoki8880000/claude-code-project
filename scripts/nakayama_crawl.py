"""JRAの「過去レース結果検索」から中山の芝レースの結果を集め、全騎乗をCSVにする。
使い方: python3 scripts/nakayama_crawl.py RAW_DIR OUT_CSV START_YYYYMM END_YYYYMM
  例: python3 scripts/nakayama_crawl.py /tmp/raw data/nakayama_turf_rides.csv 202401 202612
取得したページは RAW_DIR に保存し、2回目以降は保存済みのものを使う（JRAへの再アクセスを減らすため）。
アクセスの間隔は0.5秒あける。
"""
import re, html, os, sys, time, subprocess, csv, unicodedata
RAW, OUT, START, END = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
os.makedirs(RAW, exist_ok=True)
BASE = 'https://www.jra.go.jp/JRADB/accessS.html'
def get(cname):
    fn = os.path.join(RAW, cname.replace('/', '_') + '.raw')
    if not os.path.exists(fn) or os.path.getsize(fn) < 1000:
        subprocess.run(['curl', '-s', '-A', 'Mozilla/5.0', '-X', 'POST', '--data-urlencode', 'cname=' + cname, BASE, '-o', fn], check=False)
        time.sleep(0.5)
    return open(fn, 'rb').read().decode('cp932', 'replace')
def cl(s): return re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', ' ', s))).strip()
def jn(s): return unicodedata.normalize('NFKC', s).replace(' ', '').replace('\u3000', '')
# 1) 月のページを前へたどる
months = {}
t = get('pw01skl00999999/B3')
cur = re.search(r'検索結果.*?(\d{4})年(\d{1,2})月 (?:ご覧|次年|翌月)', cl(t))
# 最初のページは「今月」。見出しの最後の年月を今月として扱う
ym_list = re.findall(r'(\d{4})年(\d{1,2})月', cl(t)[cl(t).find('検索結果'):][:200])
if ym_list:
    y, m = ym_list[-1]; cur_ym = f'{y}{int(m):02d}'
    if START <= cur_ym <= END: months[cur_ym] = 'pw01skl00999999/B3'
todo = re.findall(r"'(pw01skl10(\d{6})/[0-9A-F]{2})'", t)
seen = set()
while todo:
    c, ym = todo.pop()
    if c in seen or ym < START: continue
    seen.add(c)
    if ym > END: continue
    months[ym] = c
    mt = get(c)
    todo += [x for x in re.findall(r"'(pw01skl10(\d{6})/[0-9A-F]{2})'", mt) if x[0] not in seen]
print('months', sorted(months), file=sys.stderr)
# 2) 各月の中山の開催日一覧 → 芝のレース
races = []
for ym in sorted(months):
    mt = get(months[ym])
    days = sorted(set(re.findall(r"'(pw01srl10(06)\d{8}(\d{8})/[0-9A-F]{2})'", mt)))
    for c, _, date in days:
        dt = get(c)
        for row in re.findall(r'(?s)<tr[^>]*>(.*?)</tr>', dt):
            m = re.search(r"(pw01sde10(06)\d+/[0-9A-F]{2})", row)
            course = cl((re.search(r'(?s)<td class="course">(.*?)</td>', row) or [None, ''])[1])
            rname = cl((re.search(r'(?s)<td class="race_name">(.*?)</td>', row) or [None, ''])[1])
            if m and course == '芝' and '障害' not in rname:  # 障害とダートは除く
                races.append((date, m.group(1)))
print('turf races', len(races), file=sys.stderr)
# 3) 各レースの結果
w = csv.writer(open(OUT, 'w', encoding='utf-8', newline=''))
w.writerow(['date', 'race_no', 'race_name', 'distance', 'going', 'field', 'place', 'waku', 'num', 'horse', 'jockey', 'pop'])
for date, c in races:
    t = get(c)
    head = cl(t[t.find('ここから本文'):][:8000])
    dist = (re.search(r'コース： ([\d,]+) メートル', head) or [None, ''])[1].replace(',', '')
    going = (re.search(r'芝 (良|稍重|重|不良)', head) or [None, ''])[1]
    rno = (re.search(r'レース結果 (\d+)レース', head) or [None, ''])[1]
    name = (re.search(r'発走時刻： \S+ (.+?) (?:\d歳|3歳以上|4歳以上)', head) or [None, ''])[1]
    name = re.sub(r'^天候 \S+ 芝 \S+ ?', '', name)
    tb = t[t.find('<tbody>'):]; tb = tb[:tb.find('</tbody>')]
    rows = re.findall(r'(?s)<tr>(.*?)</tr>', tb)
    out = []
    for r in rows:
        g = lambda k: cl((re.search(r'(?s)<td class="' + k + r'"[^>]*>(.*?)</td>', r) or [None, ''])[1])
        wk = (re.search(r'alt="枠(\d)', r) or [None, ''])[1]
        out.append([g('place'), wk, g('num'), re.sub('ブリンカー着用', '', g('horse')).strip(), jn(g('jockey')), g('pop')])
    for o in out:
        w.writerow([date, rno, name, dist, going, len(out)] + o)
print('done', file=sys.stderr)
