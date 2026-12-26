"""過去10年の有馬記念の結果ページ（data/jra/a/YYYY.raw）から全騎乗を抜き出してCSVにする。
2016年・2017年は古いページの形式、2018年以降は新しい形式に対応。
騎手名は全角・半角とスペースをそろえる（例：「Ｃ．ルメール」「C.ルメール」→「C.ルメール」、「武 豊」→「武豊」）。
使い方: python3 scripts/arima_jockeys.py data/jra/a > data/arima_rides_2016_2025.csv
"""
import re, html, sys, glob, os, unicodedata
def cl(s): return re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', ' ', s))).strip()
def jn(s): return unicodedata.normalize('NFKC', s).replace(' ', '').replace('\u3000', '')
d = sys.argv[1]
print('year,place,num,horse,age,weight,jockey,corner,f_time,pop')
for f in sorted(glob.glob(os.path.join(d, '20*.raw'))):
    y = os.path.basename(f)[:4]
    b = open(f, 'rb').read()
    t = b.decode('utf-8', 'replace') if b'utf-8' in b[:1500].lower() else b.decode('cp932', 'replace')
    rows = []
    if 'class="jockey"' in t:  # 2018年以降
        tb = t[t.find('<tbody>'):]; tb = tb[:tb.find('</tbody>')]
        for r in re.findall(r'(?s)<tr>(.*?)</tr>', tb):
            g = lambda k: cl((re.search(r'(?s)<td class="' + k + r'"[^>]*>(.*?)</td>', r) or [None, ''])[1])
            corner = '-'.join(re.findall(r'<li title="[^"]*">(\d+)</li>', r))
            rows.append([g('place'), g('num'), re.sub('ブリンカー着用', '', g('horse')).strip(), g('age'), g('weight'), g('jockey'), corner, g('f_time'), g('pop')])
    elif 'class="jocCol"' in t:  # 2017年
        for r in re.findall(r'(?s)<tr class="(?:odd|even)Row">(.*?)</tr>', t):
            g = lambda k: cl((re.search(r'(?s)<td class="' + k + r'"[^>]*>(.*?)</td>', r) or [None, ''])[1])
            rows.append([g('chakuCol'), g('umabanCol'), g('umameiCol'), g('seireiCol'), g('hutanCol'), g('jocCol'), '', g('suiteiCol'), g('ninkiCol')])
    else:  # 2016年
        i = t.find('<strong>着順</strong>'); seg = t[i:]; seg = seg[:seg.find('</table>')]
        for r in re.findall(r'(?s)<tr bgcolor="#[0-9A-F]+">(.*?)</tr>', seg):
            c = [cl(x) for x in re.findall(r'(?s)<td[^>]*>(.*?)</td>', r)]
            # 着順,枠,馬番,馬名,性齢,斤量,記号,騎手,タイム,着差,上り,体重,増減,調教師,人気
            if len(c) >= 15:
                rows.append([c[0], c[2], c[3], c[4], c[5], c[7], '', c[10], c[14]])
    for r in rows:
        r[5] = jn(r[5])
        print(','.join([y] + r))
