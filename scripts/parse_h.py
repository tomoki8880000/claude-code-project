import re,sys
d=sys.argv[1]
names=[l.split('\t')[1] for l in open(d+'/hl.txt',encoding='utf-8').read().splitlines()]
out=[]
for n in range(1,17):
    t=open(f'{d}/h/{n}.txt',encoding='utf-8').read().replace('\n',' ')
    s=t.find('1着馬（2着馬）'); e=t.find('出走・出馬投票履歴',s)
    body=t[s+len('1着馬（2着馬）'):e]
    cells=[c.strip() for c in body.split('|')]
    rows=[];cur=[]
    for c in cells:
        if re.match(r'^\d{4}年\d+月\d+日$',c) and cur: rows.append(cur);cur=[]
        cur.append(c)
    if cur: rows.append(cur)
    rows=[r for r in rows if re.match(r'^\d{4}年',r[0])]
    out.append(f"\n### {n} {names[n-1]}\n日付|場|レース|距離|馬場|頭数|着|騎手|斤量|馬体重|タイム|Rt|1着馬(2着馬)")
    nak=[0,0,0,0];d25=[0,0,0,0]
    for r in rows:
        r=r+['']*14
        dt,pl,rc,ds,bb,hd,pop,fin,jk,wt,bw,tm,rt,wn=r[:14]
        out.append('|'.join([dt,pl,rc,ds,bb,hd,fin,jk,wt,bw,tm,rt,wn]))
        try: f=int(fin)
        except: continue
        k=0 if f==1 else 1 if f==2 else 2 if f==3 else 3
        if pl=='中山' and ds.startswith('芝'): nak[k]+=1
        if ds in('芝2500',): d25[k]+=1
    out.append(f"中山芝: {'-'.join(map(str,nak))} / 芝2500m: {'-'.join(map(str,d25))}")
    for key in ['コース別成績','距離別成績','馬場状態別成績']:
        a=t.find(key,t.find('レース条件別成績  平地'));b=min([x for x in [t.find(k2,a+5) for k2 in ['人気順成績','距離別成績','馬場状態別成績','データ更新']] if x>a] )
        seg=t[a:b]
        seg=re.sub(r'1着  2着.*?3着 ?内率','',seg)
        items=re.findall(r'([^\d|]+?)\s+(\d+) \|\s+(\d+) \|\s+(\d+) \|\s+(\d+) \|\s+(\d+) \|',seg)
        items=[f"{x[0].strip().replace('  ',' ')}:{x[1]}-{x[2]}-{x[3]}-{x[4]}" for x in items if x[5]!='0']
        out.append(f"{key}: "+', '.join(items))
open(d+'/horses_summary.md','w',encoding='utf-8').write('\n'.join(out))
