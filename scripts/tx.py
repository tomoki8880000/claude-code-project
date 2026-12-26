import re,html,sys,glob
for f in glob.glob(sys.argv[1]+'/*.raw'):
    b=open(f,'rb').read()
    head=b[:1500].decode('ascii','ignore').lower()
    enc='utf-8' if 'utf-8' in head else 'cp932'
    t=b.decode(enc,'replace')
    i=t.find('ここから本文'); 
    if i<0: i=t.find('id="contents"')
    t=t[max(i,0):]
    t=re.sub(r'(?s)<script.*?</script>|<style.*?</style>','',t)
    t=re.sub(r'<br\s*/?>|</(p|div|tr|li|h\d|dd|dt)>','\n',t); t=re.sub(r'</t[dh]>',' | ',t)
    t=html.unescape(re.sub(r'<[^>]+>',' ',t))
    t=re.sub(r'[ \t\u3000]+',' ',t); t=re.sub(r'\n\s*\n+','\n',t)
    j=t.find('JRAからのお知らせ'); t=t[:j] if j>0 else t
    open(f[:-4]+'.txt','w').write(t); print(f,len(t))
