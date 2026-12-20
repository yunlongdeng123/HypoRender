"""CPU-only audit of camera bearings and input-side geometry for existing cut-in logs."""
from guide import *

def azimuth(sensor):
    row=read(sensor)
    v=row['views']['front']
    x,y,yaw=row['actors'][ACT]
    p=np.asarray(v['T_map_camera'])[:2,3]
    a,b=(p-[x,y])@world.rot(yaw)
    bearing=float(np.rad2deg(np.arctan2(b,-a)))
    relative_yaw=float(np.rad2deg(world.wrap(yaw-row['actors']['ego'][2])))
    return bearing,relative_yaw

def audit(source):
    records=[]
    for i in range(10,99):
        f=J/f'work/diff115/L1/raw{i:03d}/sensor.json'
        row=read(f)
        assert row['raw']==i and row['checkpoint']==q.MODEL and row['ok'] and not row['diffusion']
        v=row['views']['front']
        path=Path(v['path'])
        assert path==f.parent/'front.png' and sha(path)==v['sha256']
        rgb=q.load_image(path)
        assert digest(rgb)==v['rgb_sha256']
        l,t,r,b=v['owner_boxes'][ACT]
        bbox=np.zeros(rgb.shape[:2],bool)
        bbox[t:b,l:r]=True
        approx,crop=bound.canvas(rgb,bbox)
        # Bounding boxes omit the true support. This is only a triage statistic.
        # The cut-in's upper strip contains distant vehicles and their own lamps.
        visible=[p for p in peaks(approx) if p['xy'][1]>.375*H]
        bearing,yaw=azimuth(f)
        if i in SAMPLES:
            verified=read(D/f'refs/raw{i:03d}.json')
            assert verified['visible_lamps']==len(visible)
            assert verified['crop']==crop
            assert abs(bearing-verified['target_azimuth_deg'])<.00001
        records.append(dict(raw=i,target_azimuth_deg=round(bearing,5),source_azimuth_deg=round(source,5),
                            delta_azimuth_deg=round(bearing-source,5),actor_yaw_relative_ego_deg=round(yaw,5),
                            clipped=b==rgb.shape[0],owner_box=v['owner_boxes'][ACT],owner_pixels=v['owner_px'][ACT],
                            additional_owner_pixels=sum(k['owner_px'][ACT] for cam,k in row['views'].items() if cam!='front'),
                            estimated_lamps=len(visible),estimated_xy=[p['xy'] for p in visible],
                            sensor_sha256=sha(f)))
    peak=max(records,key=lambda r:r['target_azimuth_deg'])
    summary=dict(source='work/diff115/L1',raw_range=[10,98],source_raw=SOURCE,actor=ACT,
                 definition='Physical camera bearing in actor xy relative to straight rear view. Positive camera on left of vehicle. Yaw difference separately.',
                 note='Box-level light count is approximate and uses lower 62.5% of normalized RGB crop. It does not qualify a repaired image.',
                 peak_raw=peak['raw'],peak_target_deg=peak['target_azimuth_deg'],records=records)
    q.save(D/'azimuth.json',summary)
    print('peak',peak['raw'],peak['target_azimuth_deg'],'both right',[(r['raw']) for r in records if r['estimated_lamps']==2 and r['estimated_xy'][0][0]>288])
    print('second views',[(r['raw'],r['additional_owner_pixels']) for r in records if r['additional_owner_pixels']])

def verify(folder,samples,z,ref,aux):
    rows=[]
    for i in samples:
        stem=f'raw{i:03d}'
        t=load_target(i,z,aux)
        t.target()
        current=read(folder/(stem+'.json'))
        img=q.load_image(folder/(stem+'.png'))
        assert current['accepted'] and current['guide_script_sha256']==sha(D/'guide.py')
        assert current['source_sha256']==sha(J/'fullq/fixed/a17_fixed.png')
        assert current['reference_sha256']==sha(folder/(stem+'.png'))
        assert current['lamp_check']==lamp_check(t.img,img)
        assert np.all(img[~t.support]==127)
        # Verify using the actual detector, independent from our light matcher.
        target=t.mask
        l,y,r,b=t.crop
        crop=np.asarray(Image.fromarray(img).resize((r-l,b-y),Image.Resampling.LANCZOS))
        _,shape=q.foreground(crop,target[y:b,l:r])
        assert shape['accepted']
        if not aux:
            assert current['input_sha256']==sha(J/'fullq/fixed'/(stem+'.png'))
            assert current['input_sha256']==sha(J/'fullq/pe'/(stem+'.png'))
        source=ref.light
        own=current['lamp_check']
        orig=current['fixed_lamp_check']
        if len(t.light)==2:
            # Raw transport without the 2D pair-centre correction. Lower than
            # the fixed reference suggests the geometric term helps on its own.
            projected=plane_and_map(t,ref)(t.light)[0]
            err=float(np.linalg.norm((source-projected).mean(axis=0))/np.ptp(source[:,0]))
            print(i,'orig',orig.get('shift_relative_to_gap'),'transport',round(err,5),'output',own['shift_relative_to_gap'])
        else:err=None
        rows.append(dict(**current,shape=shape,unregistered_projection_error_source_units=err,
                         outside_support_guide_pixels=int((img[~t.support]!=127).any(1).sum())))
    return dict(records=rows,review_sha256=sha(folder/'review.jpg'),guide_ok=sum(x['accepted'] for x in rows))

if __name__=='__main__':
    z=height()
    ref=load_reference(z)
    audit(ref.azim)
    summary=dict(stage='pre-Qwen reference geometry only',
                 source='CAM_FRONT raw010 actual image intersected with source actor ownership and annotation',
                 script=sha(D/'guide.py'),audit=sha(Path(__file__)),azimuth_sha256=sha(D/'azimuth.json'),
                 primary=verify(D/'refs',SAMPLES,z,ref,False),
                 auxiliary=verify(D/'aux',(10,28,35,45),z,ref,True))
    q.save(D/'verification.json',summary)
