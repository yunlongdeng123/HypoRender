"""Generate a clock-only patch for scene065 I10. Does not touch an active runtime."""
import math,hashlib,json
from pathlib import Path
W=Path('/root/autodl-tmp/_wsjob')
BASE=W/'s1_identity_20261230/runtime'
FRAMES=W/'s1_multiview_a9_20261204/data/frames.json'
CAMS=('CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT')
MODEL='9bc4917ece9bcdc7ab3b8983813237d0b880cea73191fb1192ec822f4537bc27'
RENDER='ef666039431cf1a238acad2e4d85e92e5efb21e754386c668df70947a3728468'
def sha(b):return hashlib.sha256(b).hexdigest()
def frozen(path,digest):
    b=path.read_bytes()
    if sha(b)!=digest:raise ValueError('Clock reference changed: '+str(path))
    return json.loads(b)
def payload():
    frames=frozen(FRAMES,'b74b71ce838bd40b6195b2ff3eb2c4fcbaef15f5a22047a15ad38dd3ec53a6d0')
    views=frozen(BASE/'views.json','0e2a66bc58ad30392859f0da6a1a293a867e43231df8ef76fca149ff67ffeaf0')
    roster=frozen(BASE/'evidence/actor_roster.json','f217eeb4d09d2f9a05b5d60dac0cacc496b50d90db0acb1e5c084a430399d7db')
    ids=frozen(BASE/'config_C.json','d0bc09831c3488e9db7eb05e35fe78e785e337de65e953a3398b7f554ac7328e')['dynamic_actor_ids']
    uuids=[roster[str(j)] for j in ids]
    if len(set(uuids))!=16 or len(frames)!=199 or len(views)!=597:raise ValueError('scene scope mismatch')
    starts=[int(r['timestamp_us']) for r in frames]
    # Preserve integer differences across frames, never interpolate Unix time as float32.
    offsets=[]
    for f in frames:
        objects={o['track_id']:o for o in f['objects']}
        if len(objects)!=len(f['objects']):raise ValueError('repeated track')
        row=[]
        for a in uuids:
            if a not in objects:row.append(None);continue
            x,y,_=objects[a]['center_vehicle']
            row.append(.1*(.5-math.atan2(y,x)/(2*math.pi)))
        offsets.append(row)
    times=[[None]*3 for _ in range(199)]
    for v in views:
        i,k=v['raw'],CAMS.index(v['camera'])
        if v['frame_timestamp_us']!=starts[i] or times[i][k] is not None:raise ValueError('frame assignment')
        times[i][k]=[v['timestamp_s'],v['model_timestamp']]
    doc=dict(schema=1,ids=ids,tracks=uuids,starts_us=starts,offsets=offsets,cameras=CAMS,times=times)
    return (json.dumps(doc,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
def prepare(path):
    """Write immutable scan_inputs.json beside editable_models.py. Return its SHA-256."""
    p=Path(path)
    if p.is_dir() or p.name=='base_code':p=p/'scan_inputs.json'
    if p.name!='scan_inputs.json':raise ValueError('Expected base_code or path to scan_inputs.json')
    data=payload()
    if p.exists():
        if p.read_bytes()!=data:raise ValueError('Existing scan input differs')
    else:
        with p.open('xb') as handle:handle.write(data)
    return sha(data)
def replace(source,old,new):
    if source.count(old)!=1:raise ValueError('Patch requires one exact match')
    return source.replace(old,new)
def patch_rendering(source: str)->str:
    """Use the same velocity in the child branch. Do not clamp physical raw198 to 1.98."""
    if sha(source.encode())!=RENDER:raise ValueError('Expected I10 rendering.py')
    return replace(source,"""            lo=max(-1.98,float(cam.timestamp)-.01);hi=min(1.98,float(cam.timestamp)+.01)
            pp,_,_=self.bank.pose_for(cam,hi);pm,_,_=self.bank.pose_for(cam,lo);velocity=((pp-pm)/max(hi-lo,1e-6))[h.dense_ids]""",
        """            velocity=self.bank.velocity_for(cam)[h.dense_ids]""")
def patch(source: str)->str:
    if sha(source.encode())!=MODEL:raise ValueError('Expected I10 editable_models.py')
    i=source.index('    def pose_for(self,cam,')
    j=source.index('    def residual_at(self,raw):',i)
    source=source[:i]+METHODS.replace('@PIN@',sha(payload()))+source[j:]
    source=replace(source,'    def _raw_correction(self,cam,timestamp):','        self._scan_init(roster,av)\n\n    def _raw_correction(self,cam,timestamp):')
    source=replace(source,'    def pose(self,timestamp):',"""    def pose(self,timestamp):
        # Keep the original translated_actor(timestamp) wrapper in the call path.
        if isinstance(timestamp,tuple) and timestamp[0]=='scan':
            return self._scan_pose(timestamp[1],timestamp[2],self.enabled_residual)""")
    i=source.index('            dt=.01\n')
    j=source.index('            features=torch.cat((features[:,:1]',i)
    return source[:i]+'            velocity=self.bank.velocity_for(cam)\n'+source[j:]
METHODS="""
    def _scan_init(self,roster,av):
        import hashlib
        payload=Path(__file__).with_name('scan_inputs.json').read_bytes()
        if hashlib.sha256(payload).hexdigest()!='@PIN@':raise ValueError('scan clock input changed')
        doc=json.loads(payload)
        if doc['ids']!=self.actor_ids or doc['tracks']!=[roster[str(a)] for a in self.actor_ids]:
            raise ValueError('scan actor order mismatch')
        self._scan_start=doc['starts_us']
        self._scan_offset=doc['offsets']
        self._scan_cam={v:k for k,v in enumerate(doc['cameras'])}
        self._scan_time=doc['times']
        if not np.array_equal(av,np.isfinite(np.asarray(self._scan_offset,dtype=float))):
            raise ValueError('scan availability mismatch')
        views=json.loads(Path(self.args.front3_views).read_bytes())
        seen=set()
        for view in views:
            i,k=view['raw'],self._scan_cam[view['camera']]
            if (i,k) in seen or self._scan_start[i]!=view['frame_timestamp_us'] or self._scan_time[i][k]!=[view['timestamp_s'],view['model_timestamp']]:
                raise ValueError('scan camera clock mismatch')
            seen.add((i,k))
        if len(seen)!=597:raise ValueError('scan camera coverage')
        rows=[[self._scan_plan(i,t[0]-self._scan_start[i]*1.e-6) for t in ts] for i,ts in enumerate(self._scan_time)]
        dev=self.base_positions.device
        x=np.asarray(rows)
        for name,value,dtype in [('j',np.arange(len(av[0])),torch.long),('indices',x[...,:2],torch.long),('weights',x[...,2:],torch.float32)]:
            self.register_buffer('_scan_'+name,torch.as_tensor(value,dtype=dtype,device=dev),persistent=False)

    def _scan_plan(self,i,offset):
        # Endpoints belong to the uninterrupted run containing this raw.
        # Without a bracket, hold the raw observation and use zero velocity.
        if not math.isfinite(offset):raise ValueError('nonfinite scan query')
        starts=self._scan_start
        scans=self._scan_offset
        result=[]
        for j,anchor in enumerate(scans[i]):
            result.append((i,i,0.,0.))
            if anchor is None:continue
            direction=1 if offset>=anchor else -1
            a=i
            while 0<=a+direction<len(starts):
                b=a+direction
                if scans[b][j] is None or abs(abs(starts[b]-starts[a])-100000)>5000:break
                ta=(starts[a]-starts[i])*1e-6+scans[a][j]
                tb=(starts[b]-starts[i])*1e-6+scans[b][j]
                dt=tb-ta
                if direction*dt<=0:break
                w=(offset-ta)/dt
                if 0.<=w<=1.:
                    # Signed derivative per model time unit (0.2 model sec / real sec).
                    result[-1]=(a,b,w,5./dt)
                    break
                if w<=1.:break
                a=b
        return result

    def _scan_query(self,cam,timestamp=None):
        i=int(cam.raw)
        if not 0<=i<199:raise ValueError('invalid observation raw')
        k=self._scan_cam[cam.camera_name]
        when,model_time=self._scan_time[i][k]
        if not abs(float(cam.timestamp)-model_time)<1.e-7:raise ValueError('bad camera timestamp')
        if timestamp is None or float(timestamp)==float(cam.timestamp):
            ix=self._scan_indices[i,k]
            ws=self._scan_weights[i,k]
        else:
            dt=(float(timestamp)-float(cam.timestamp))*5.
            row=self._scan_plan(i,(when-self._scan_start[i]*1e-6)+dt)
            plan=torch.as_tensor(row,device=self.base_positions.device,dtype=self.base_positions.dtype)
            ix,ws=plan[:,:2].long(),plan[:,2:]
        a,b=ix.unbind(-1)
        return i,a,b,ws[:,:1],ws[:,1:]

    def _scan_pose(self,cam,timestamp,residual,velocity=False):
        i,a,b,w,inv=self._scan_query(cam,timestamp)
        j=self._scan_j
        # Undo each source's artificial z offset, then apply the observation's offset once.
        pa=self.base_positions[a,j]-self._frame_delta[a]
        pb=self.base_positions[b,j]-self._frame_delta[b]
        if residual:
            ra=self.residual[a,j]
            rb=self.residual[b,j]
            z=torch.lerp(ra,rb,w).tanh()
            bound=self.args.editable_pose_translation_bound_m*self.scale
        if velocity:
            dp=pb-pa
            if residual:dp=dp+bound*(1.-z[:,:3].square())*(rb[:,:3]-ra[:,:3])
            return dp*inv
        p=torch.lerp(pa,pb,w)+self._frame_delta[i]
        qa=self.base_quaternions[a,j]
        qb=self.base_quaternions[b,j]
        # Adjacent quaternions already share a hemisphere in TrackBank.__init__.
        q=F.normalize(torch.lerp(qa,qb,w),dim=-1)
        if residual:
            p=p+z[:,:3]*bound
            qr=F.normalize(torch.cat((torch.ones_like(z[:,:1]),z[:,3:]*(math.radians(self.args.editable_pose_rotation_bound_deg)/2)),1),dim=1)
            q=qmul(q,qr)
        return p,q,self.available[i]

    def pose_for(self,cam,timestamp=None):
        if not getattr(cam,'legacy_front',True):
            return self.pose(('scan',cam,timestamp))
        t=cam.timestamp if timestamp is None else timestamp
        p,q,av=self.pose(t)
        return p+self._raw_correction(cam,t),q,av

    def base_pose_for(self,cam):
        if not getattr(cam,'legacy_front',True):
            return self._scan_pose(cam,None,False)[:2]
        p,q=self.base_pose(cam.timestamp)
        return p+self._raw_correction(cam,cam.timestamp),q

    def velocity_for(self,cam):
        if not getattr(cam,'legacy_front',True):
            return self._scan_pose(cam,None,self.enabled_residual,velocity=True)
        # Exactly preserve the original native-front channel.
        lo=max(-1.98,float(cam.timestamp)-.01)
        hi=min(1.98,float(cam.timestamp)+.01)
        pp,_,_=self.pose_for(cam,hi)
        pm,_,_=self.pose_for(cam,lo)
        return (pp-pm)/max(hi-lo,1.e-6)

"""

