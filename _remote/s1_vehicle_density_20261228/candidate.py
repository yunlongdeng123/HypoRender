"""Apply the exact control series reader to fresh 5K outputs."""
import audit_series as x
from pathlib import Path
import sys
path=x.J/'P05/job'
x.a.path=lambda n:path/('formal_R' if n==2000 else 'formal_SH')
summary=x.read(path/'complete.json')
last=None
for n,k in [(2000,'first'),(5000,'second')]:
    x.initial['stages'][str(n)]['checkpoint']=summary[k]['sha256']
    entry,cur=x.calc(n,last)
    x.save(x.here/('track_P05.json' if n==5000 else 'track_P02.json'),entry)
    last=cur
    print(n,entry['actors']['a17'])
