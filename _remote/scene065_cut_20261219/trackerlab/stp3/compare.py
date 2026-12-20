"""Paired 3-front versus 3-front + 3-black-rear predictions at identical timestamps."""
from score import D,np,read,h,json,a17,Scene,J

def main():
    trials=[read(D/f'cpu_stream_actual_{n}_probe.json') for n in (3,6)]
    assert all(t['ok'] for t in trials) and trials[0]['inputs']==trials[1]['inputs']
    frames=read(D.parent/'inputs.json')
    states={r['raw']:r for r in read(J/frames['case']/'rollout.json')['states'] if 'plan' in r}
    sc=Scene()
    # Cell centers at -49.75 + 0.50 i m. This slice is 60 x 24 = 1440 cells.
    ahead=(slice(100,160),slice(88,112))
    rows=[]
    for pair in zip(*(t['steps'] for t in trials)):
        raw=pair[0]['raw']
        assert raw==pair[1]['raw']
        roi,_,_=a17(sc,frames['frames'][raw//5],states[raw])
        masks=[]
        outputs=[]
        for rec in pair:
            assert h((D/rec['path']).read_bytes())==rec['sha256']
            with np.load(D/rec['path'],allow_pickle=False) as arr:
                car=arr['vehicle']
                masks.append(car)
                outputs.append(dict(a17=int(car[roi].sum()),forward=int(car[100:].sum()),
                    rear=int(car[:100].sum()),total=int(car.sum()),ahead=int(car[ahead].sum()),
                    peak=round(float(arr['scores'][0,roi].max()),6)))
        changed=masks[0]^masks[1]
        rows.append(dict(raw=raw,total_a17=int(roi.sum()),front3=outputs[0],black6=outputs[1],
                         changed_a17=int(changed[roi].sum()),changed_forward=int(changed[100:].sum()),
                         changed_rear=int(changed[:100].sum()),changed_total=int(changed.sum()),
                         changed_ahead=int(changed[ahead].sum())))
    assert len(rows)==4
    out=dict(method='Current-step vehicle head only. Forward x >= 0 vs behind rear axle x < 0. Ahead is x in [0,30) m and |y| < 6 m (1440 cells). Changed counts XOR across masks. No rear image GT. Counts are not measurements of false positives.',steps=rows)
    (D/'paired.json').write_text(json.dumps(out,indent=2)+'\n')
    print(rows)

if __name__=='__main__':
    main()
