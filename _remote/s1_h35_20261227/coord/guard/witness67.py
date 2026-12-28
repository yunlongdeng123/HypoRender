from road_near import *
def run():
    a,views,tab,ref=setup("Z05")
    info=inputs()
    rows={}
    for side in (1,3):
        cam=camera("Z05",a,views,69,side);p,K,rot=cam
        resp,sh=calc(a,info[69,side],cam,ref['uid0'],1)
        h,z,w,c=[np.concatenate(x) for x in zip(*terms)]
        s=np.argsort(-c.mean(axis=1));h=h[s];m=c.mean(1)[s]
        assert len(h)==len(np.unique(h))
        print(side,'count',len(h),'top',[(int(a['uid'][j]),round(float(f),4),int(a['birth'][j]),np.round(p[j],2).tolist(),np.round(a['sd'][j],2).tolist()) for j,f in zip(h[:5],m)])
        for j,f in zip(h,m):
            uid=int(a['uid'][j])
            rec=rows.setdefault(uid,dict(uid=uid,birth=int(a['birth'][j]),lineage=int(a['lineage'][j]),
                world=world(a['xyz'][j]).tolist(),delta=(world(a['xyz'][j])-tab['pt'][a['lineage'][j]]).tolist(),
                scales=a['sd'][j].tolist(),opacity=float(a['op'][j]),cams={}))
            rec['cams'][side]=dict(mass=float(f),pos=p[j].tolist())
    ctrs=np.asarray([np.array(views[i,'CAM_FRONT']['T_source_world_from_camera'])[:3,3] for i in TRAIN])
    for rec in rows.values():
        offset=rec['world']-ctrs;k=int(np.argmin(np.linalg.norm(offset,axis=1)))
        i=TRAIN[k];mat=np.asarray(views[i,'CAM_FRONT']['T_source_world_from_camera'])
        rec.update(nearest=i,closest_front=(offset[k]@mat[:3,:3]).tolist(),distance=float(np.linalg.norm(offset[k])))
    print('uids',len(rows),'near',min(x['distance'] for x in rows.values()),max(x['distance'] for x in rows.values()))
    save(HERE/'witness67.json',dict(tool=sha(__file__),source=ref,count=len(rows),rows=list(rows.values())[:64]))
if __name__=='__main__':run()
