import re,html,glob,sys
def cl(s): return re.sub(r'\s+',' ',html.unescape(re.sub(r'<[^>]+>',' ',s))).strip()
for f in sorted(glob.glob(sys.argv[1]+'/*.raw')):
    t=open(f,'rb').read().decode('cp932','replace')
    i=t.find('ここから本文');t=t[i:]
    hd=cl(t[:6000])
    m=re.search(r'(\d{4}年\d+月\d+日（.）) (\S+) .*?天候 (\S+) 芝 (\S+)',hd); 
    c=re.search(r'コース： ([\d,]+) メートル （(\S+)）',hd)
    nm=re.search(r'発走時刻： \S+ (.*?) (?:2歳|3歳|障害)',hd)
    rows=re.findall(r'(?s)<tr>(.*?)</tr>',t)
    out=[]; n=len([r for r in rows if 'class="horse"' in r])
    for r in rows:
        if 'class="horse"' not in r: continue
        g=lambda k: cl((re.search(r'(?s)<td class="'+k+r'"[^>]*>(.*?)</td>',r) or [None,''])[1])
        out.append(f"{g('place')}着 {g('waku')}枠{g('num')}番 通過[{g('corner')}] 上り{g('f_time')}")
    tm=re.search(r'class="time">([\d:.]+)',t)
    print(f"{m.group(1) if m else ''} {m.group(2) if m else ''} {nm.group(1) if nm else ''} 芝{c.group(1) if c else ''} 天候{m.group(3) if m else ''} 馬場:{m.group(4) if m else ''} {n}頭")
    for o in out[:5]: print('   ',o)
