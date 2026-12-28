"""Inspect near/far threshold crossings, restricting to stable two-camera solo hits."""
import readout as r
import numpy as np
def examine(a,b,m):
    stable=a['sh'].all(1)&b['sh'].all(1)
    flip=m&stable&a['ok'].all(1)&~b['ok'].all(1)
    take=flip[:,None]&~b['ok']
    def part(k):
        t=take&b[k]
        if not t.any():
            return dict(n=0)
        def quant(v):
            return np.round(np.percentile(v[t],[10,50,90]),6).tolist()
        def cmp(x):
            return dict(z_error_m=quant(x['z']-x['gt']),solo_error_m=quant(x['solo_z']-x['gt']),
                alpha=quant(x['alpha']),solo_alpha=quant(x['solo_alpha']),owner=quant(x['owner']),
                static=quant(x['static']),other=quant(x['weights'][:,:,2]))
        v=b['weights'][t]-a['weights'][t]
        return dict(n=int(t.sum()),front=int(t[:,0].sum()),before=cmp(a),after=cmp(b),
            z_delta_m=quant(b['z']-a['z']),solo_delta_m=quant(b['solo_z']-a['solo_z']),
            target_delta=quant(b['owner']-a['owner']),static_delta=quant(b['static']-a['static']),
            other_delta=quant(b['weights'][:,:,2]-a['weights'][:,:,2]),
            weight_gained_05=[int(x) for x in (v>.05).sum(0)],weight_lost_05=[int(x) for x in (v<-.05).sum(0)],
            barely_out_05m=int((t&(np.abs(b['z']-b['gt'])<.2+.025*b['gt'])).sum()))
    return dict(rays=int(flip.sum()),views=int(take.sum()),near=part('near'),far=part('far'))
if __name__=='__main__':
    r.b.configure('S1')
    a,_,ca=r.load('S2')
    b,_,cb=r.load('S3')
    r.compute(a)
    r.compute(b)
    assert all(np.array_equal(a[k],b[k]) for k in ['name','beam','gt'])
    g=r.groups(a)
    rows={n:examine(a,b,m) for n,m in g.items()}
    prior=r.read(r.H/'switches.json')['pairs']['S2_S3']
    assert all(row['rays']==prior[n]['lost'][0] and row['near']['n']+row['far']['n']==row['views'] for n,row in rows.items())
    r.write('lost.json',dict(source=r.sha(__file__),inputs=[ca,cb],
        definition='S2 composed pass to S3 miss on same beam with both solo views passing at both stages. Count failed views only. Before S2, after S3. Percentiles 10/50/90. Mass change >0.05 in target/static/other order. Barely out = miss smaller than 5 cm beyond threshold.',groups=rows))
    for n in ['all','054_FR_a17','a19','a7','184_LF_a23','a3']:
        x=rows[n]
        for k in ['near','far']:
            q=x[k]
            if q['n']:
                print(n,k,q['n'],q['front'],q['weight_gained_05'],q['barely_out_05m'],*[q[u][1] for u in ['z_delta_m','solo_delta_m','target_delta','static_delta','other_delta']])
