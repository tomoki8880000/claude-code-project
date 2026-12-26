import re,html,glob,sys
for f in sorted(glob.glob(sys.argv[1]+'/*.raw')):
    t=open(f,'rb').read().decode('cp932','replace')
    i=t.find('ここから本文');t=t[i:]
    t=re.sub(r'(?s)<script.*?</script>|<style.*?</style>','',t)
    t=re.sub(r'(?s)<td class="odds">.*?</td>|<td class="pop">.*?</td>','',t)
    t=re.sub(r'<br\s*/?>|</(p|div|li|h\d|dd|dt)>',' ',t);t=re.sub(r'</tr>','\n',t);t=re.sub(r'</t[dh]>',' |',t)
    t=html.unescape(re.sub(r'<[^>]+>',' ',t));t=re.sub(r'[ \t\u3000]+',' ',t);t=re.sub(r'\n\s*\n+','\n',t)
    j=t.find('払戻金'); 
    print('=====',f.split('/')[-1]); print(t[:j][:2600])
