"""Bind the inputs of an offline a17 intervention test. No inference, external photos or clip fallback."""
import hashlib,json,os,sys
from pathlib import Path
import numpy as np
from PIL import Image
from gates import frame,normalize,temporal

D=Path(__file__).resolve().parent
J=D.parent
R=J/'recam'
sys.path.insert(0,str(J))
from reuse import MODEL,L,native
from world import read,write,h

MODELS={'ReCamDriving.ckpt':'873c9836f729d242414ad0f2d9dbaa85eff2963cf0879a1c46d03c3d2216c1e6',
        'Wan2.1_VAE.pth':'38071ab59bd94681c686fa51d75a1968f64e470262043be31f7a094e442fd981'}
GUIDED='7a68c4e80ff6b35b0b67d975ad91ff494d4172c57b364fa8b9e71bd965a255dc'
SERVICE='36b027847204698c2fa4eedc7dbd659780d1e6e77d94441423472506ec1e3e83'
CASES=dict(probe=[45,60,75,95],short=list(range(67,84)),episode=list(range(10,99)))

def require(ok,msg):
    if not ok:raise ValueError(msg)


def sha(p):
    return h(p.read_bytes())


def rgb(p):
    with Image.open(p) as im:
        require(im.mode=='RGB' and im.size==(480,320),'expected 480x320 RGB')
        return np.array(im)


def state(i,load_maps=True,root=L):
    require(10<=i<=98 and root in (L,J/'work/clean115/L1'),'episode')
    key=f'raw{i:03}'
    d=root/key
    doc=d/'sensor.json'
    rec=read(doc)
    require(rec['ok'] and rec['raw']==i and rec['checkpoint']==MODEL and rec['diffusion'] is False,'35K receipt')
    require(rec['renderer']=='native_35k_gpu_causal_ground_color','renderer')
    require('a17' in rec['actors'] and len(rec['views'])==3,'actor metadata')
    if i>10:
        require(rec['road_atlas']['history']==[0,i-1] and rec['road_atlas']['raw']==i,'road support time')
    v=rec['views']['front']
    require(v['owner_px']['a17']>0,'a17 visibility')
    require(v['repair']['changed_protected_px']==0,'cleaner touched protected pixels')
    clean=d/'front.png'
    require(v['path']==str(clean) and sha(clean)==v['sha256'],'clean hash')
    n=native(d,'front')
    b=dict(raw=i,stem=key,root=d,clean=clean,native=n,sensor=sha(doc),
           receipt=rec,card=dict(raw=i,timestamp_us=rec['timestamp_us'],camera='front',
                    sensor=sha(doc),clean=v['sha256'],native=sha(n),owner=v['owner_sha256']))
    if load_maps:
        src=J/'fullq/masks'/key/'front.npz'
        with np.load(src,allow_pickle=False) as z:
            for k,j in [('owner','owner'),('depth','depth'),('rgb','native_rgb')]:
                require(h(z[k].tobytes())==v[j+'_sha256'],'mismatched '+k)
            require(np.array_equal(z['rgb'],rgb(n)),'native rgb')
            m=z['owner']==18
        require(int(m.sum())==v['owner_px']['a17'],'visible support')
        require(not np.any((rgb(n)!=rgb(clean))[m]),'road correction inside a17')
        b.update(mask=m)
    return b


def require_candidate(row,b,p):
    i=b['raw']
    require(row['raw']==i and row['camera']=='front' and row['episode']=='work/diff115/L1','wrong target')
    require(row['sensor_sha256']==b['sensor'] and row['input_sha256']==sha(b['clean']),'camera or source mismatch')
    require(row['output_sha256']==sha(p),'stale Qwen output')
    require(row['approved'] is True and row['qwen_steps']==8 and type(row['attempt']) is int and row['attempt']>=1,'rejected Qwen')
    require(row['reference_raw']==10 and type(row['source_latest_raw']) is int and
            row['reference_raw']<=row['source_latest_raw']<=i,'reference time')
    q,a,m=rgb(p),rgb(b['clean']),b['mask']
    require((q[m]!=a[m]).any() and not (q[~m]!=a[~m]).any(),'owner support')
    return q


def binding(case,i):
    require(i in CASES[case],'case')
    b=state(i)
    dest=J/'cutgate'/case/'admitted'/b['stem']
    p=dest/'front.png'
    doc=dest/'receipt.json'
    require(doc.resolve()==doc and p.resolve()==p,'unexpected symlink')
    row=read(doc)
    im=require_candidate(row,b,p)
    require(not row['reject'] and not row['metrics']['reject'] and row['metrics']['outside']==0,'candidate alarms')
    origin=dest.parent.parent/f"try{row['attempt']:02d}"
    man=read(origin/'manifest.json')
    job,=[j for j in man['jobs'] if j['raw']==i]
    pred=origin/job['output']
    assignment=row['binding']
    require(assignment==job['new_source_binding'] and assignment['mode']=='production','guide role')
    require(sha(pred)==row['prediction_sha256'] and sha(pred.with_suffix('.json'))==row['record_sha256'],'prediction')
    require(sha(dest.parent.parent/'prompts'/(b['stem']+'.json'))==assignment['pe_sha256'],'PE')
    require(sha(origin/job['primary'])==assignment['input_sha256'] and
            sha(origin/man['references'][job['layer']])==assignment['fixed_reference_sha256'],'input roles')
    decisions=dest.parent.parent.glob('try[0-9][0-9]/decision.json')
    require(any(r==row for reg in decisions for r in read(reg)['rows']),'unregistered Qwen approval')
    require(row==read(doc),'receipt changed')
    b.update(source=p,condition=b['clean'])
    b['card'].update(source=sha(p),condition=sha(b['clean']),admission=sha(doc),attempt=row['attempt'])
    return b


def inspect_input(b,prev=None):
    n,a,q,m=rgb(b['native']),rgb(b['clean']),rgb(b['source']),b['mask']
    report=frame(n,a,a,q,m)
    now=normalize(q,a,m)
    time=temporal(prev,now)
    return dict(binding=b['card'],audit=report,time=time,reject=report['reject']+time['reject']),now


def readiness(case):
    require(__debug__,'disallow Python -O for receipt checks')
    out=[]; prev=None
    for i in CASES[case]:
        try:
            b=binding(case,i)
            row,now=inspect_input(b,prev if case!='probe' else None)
            prev=now
            out.append(dict(raw=i,**row))
        except (ValueError,KeyError,TypeError,OSError,AssertionError) as e:
            prev=None
            out.append(dict(raw=i,reject=[type(e).__name__,str(e).replace(str(J)+'/','')]))
    return dict(case=case,expected=len(out),approved=sum(not row['reject'] for row in out),
                rejected=[row['raw'] for row in out if row['reject']],inputs=out)


def consecutive(bars):
    ids=[b['raw'] for b in bars]
    require(1<=len(ids)<=17 and ids==list(range(ids[0],ids[-1]+1)),'non-consecutive history')
    for l,r in zip(bars,bars[1:]):
        require(90000<=r['card']['timestamp_us']-l['card']['timestamp_us']<=110000,'nonuniform time')
    require(all(b['condition']==b['clean'] for b in bars),'wrong condition')
    return ids


def decision_ticks():
    ep=read(L/'rollout.json')
    times=[r['raw'] for r in ep['states'] if 'plan' in r and r['raw']>=10]
    require(times==list(range(10,96,5)) and ep['states'][-1]['raw']==98,'decision contract changed')
    return times


if __name__=='__main__':
    case=sys.argv[1]
    out=readiness(case)
    print(json.dumps(out,allow_nan=False,indent=2))
    sys.exit(int(bool(out['rejected'])))
