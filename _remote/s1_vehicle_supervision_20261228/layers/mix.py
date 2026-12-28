"""Cross-check how much static and other-actor mass remains where solo succeeds but full scene is far."""
from readout import *
def split(x,m):
    def n(v):return count(m&v)
    u=x['static']
    v=x['weights'][:,:,2]
    same=abs(x['owner']-x['solo_alpha'])<1.e-5
    almost_static=(v<1.e-5)&(u>.01)
    full=x['covered']&x['sc']
    both=x['ok']&x['sh']
    err=x['z']-x['solo_z']
    return dict(n=count(m),static_above_other=n(u>v),static_above_90pct_non_target=n(u>9*v),static_ge_05=n(u>=.05),
        other_ge_05=n(v>=.05),static_alone=n(almost_static),owner_match_static_alone=n(almost_static&same),
        static_alone_mean_delta_m=avg(err[m&almost_static]),delta_m_q10_50_90=vect(np.quantile(err[m],[.1,.5,.9])) if m.any() else None)
def run(t):
    x,manifest,ck=load(t)
    compute(x)
    r=read(H/(t+'.json'))
    assert r['manifest']==manifest and r['checkpoint']==ck
    out={}
    for name,m in groups(x).items():
        if name not in ['all','a3','a17','a7','079_FR_a3','094_FR_a3']:continue
        base=m[:,None]&x['sh']&x['far']
        assert count(base)==r['groups'][name]['both_views']['far_solo_good']
        out[name]=dict(all=split(x,base),front=split(x,base&np.array([True,False])),side=split(x,base&np.array([False,True])))
        print(t,name,out[name]['all'])
    write('mass_'+t+'.json',dict(arm=t,capture=manifest,readout=sha(H/(t+'.json')),source=sha(__file__),groups=out,
        definition='Solo covered and in tolerance, scene covered but too far. Static alone means static mass > .01 and other dynamic mass < 1e-5. Owner match requires abs(owner-solo_alpha)<1e-5 as well. Mass fractions do not identify mixed-scene component depths.'))
if __name__=='__main__':
    b.configure('S1')
    for t in sys.argv[1:]:
        assert t in FLOW
        run(t)

