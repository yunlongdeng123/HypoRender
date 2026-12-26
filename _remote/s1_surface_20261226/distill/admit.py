"""Bounded, single-camera probe. Missing support is a scientific rejection, not a process failure."""
from refresh import *

def support(views):
    masks=[]
    for i,a in enumerate(views):
        n=np.zeros((320,480),dtype=np.int32)
        for j in GUIDES:
            if j==i:continue
            b=views[j]
            y,x,_=project(a,b,a['guide'],b['guide'])
            n[y,x]+=1
        m=n>=3
        if not m.any():return dict(reason='no_pixels',position=i)
        if not cv2.erode(m.astype('B'),np.ones((3,3),'B')).any():
            return dict(reason='empty_detail_interior',position=i)
        masks.append(m)
    for i in range(15):
        for j,k in [(i,i+1),(i+1,i)]:
            a,b=views[j],views[k]
            for label,s,d in [('eligible',a['eligible'],b['eligible']),('admit',a['admit'],b['admit']),('accept',masks[j],masks[k])]:
                if not len(project(a,b,s,d)[0]):
                    return dict(reason='no_correspondence',mask=label,position=j,other=k)
    return None

def main(folder):
    tic=time.monotonic()
    assert folder.name.startswith('A') and not folder.is_symlink()
    with (folder/'refresh.lock').open('a') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        data=current(folder)
        views,m,rc,q,teacher,weight,refs=data
        assert sha(weight)==m['checkpoint_sha256']==A_SHA
        approved=read(ARCHIVE/'vc01/spec.json')
        assert all(refs[k]==approved[k] for k in ['teacher_sha256','world_sha256'])
        reason=support(views)
        if reason:
            assert not (folder/'refresh.json').exists()
            result=dict(student=read(folder/'student.json'),teacher_receipt=sha(teacher/'receipt.json'),
                diagnostic_pass=False,admitted_for_training=False,optimizer_steps=0,decision=reason,
                admission_source=sha(__file__),seconds=time.monotonic()-tic)
            save(folder/'done.json',result)
            print('rejected, zero updates',reason)
        else:
            prepare(folder,lambda:data,'A')
            save(folder/'timing.json',dict(admission_source=sha(__file__),seconds=time.monotonic()-tic))

if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='--selftest':
        views,_,_=archive()
        assert support(views) is None
        views[0]['guide'][:]=False
        assert support(views)==dict(reason='no_pixels',position=0)
        print('archived masks have support, empty mask rejected')
    else:main(trial(sys.argv[1]))
