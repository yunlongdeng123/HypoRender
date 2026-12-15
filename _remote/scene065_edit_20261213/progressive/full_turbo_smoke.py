"""Replay the three cameras cold, extending the measured smoke if necessary.

Use full_turbo_smoke.py run|verify replay with the full_turbo.py options.
This entrypoint preserves the pinned four/clip/full implementation. It never
counts load time or sleep towards the smoke. Seconds come from the released
synchronized generation loop, not GPU kernel events.
"""
from types import SimpleNamespace
import full_turbo as base

base.require(base.DRIVER=="38f8df92b707c81d778f61d95eecf97bd23fee2a69ce2e2e04be3d3e4e0d7887",
             "Unexpected Turbo implementation")
EXTENSION=base.sha(__file__)
Original=base.Session


class Additional(Original):
    def previous(self,stage):
        base.require(stage=="four","Supplement requires the original four-camera-time manifest")
        return self.original_four


class Replay(Original):
    def execute(self,action,fd):
        if self.stage!="replay" or action=="prepare":
            return super().execute(action,fd)
        try:
            # The original code writes all three cold camera receipts before
            # checking the time gate. It publishes no gate on a short smoke.
            return super().execute(action,fd)
        except ValueError as exc:
            if str(exc)!="Insufficient smoke time":
                raise
        four=self.previous("four")
        cold=self.measure(action,fd)
        elapsed=four["seconds"]+cold["seconds"]
        base.require(elapsed<600 and cold["calls"]==3,"Unexpected cold replay")
        extras=[]
        while elapsed<600:
            index=len(extras)
            raw=(39,77,58)[index%3]
            print("Additional cold replay",index+1,raw,"after",elapsed,"seconds",flush=True)
            extra=self.additional(index,raw,four,action,fd)
            base.require(extra["seconds"]>0 and extra["calls"]==3,"No replay progress")
            extras.append(dict(raw=raw,matched_rgb=3,**extra))
            elapsed+=extra["seconds"]
        proof=dict(verified=True,case=self.case,stage="replay",checkpoint=base.MODEL,
            driver=base.DRIVER,capture=base.entry(self.capture),steps=8,seed=42,
            training=0,formal_recam=False,model_receipt=base.sha(self.model_receipt),
            visual_acceptance=False,matched_rgb=3,real_cuda_s=elapsed,
            smoke_driver=EXTENSION,additional_replays=extras,
            total_matched_rgb=3*(1+len(extras)),total_replay_calls=3*(1+len(extras)),
            total_replay_seconds=elapsed-four["seconds"],
            time_basis="synchronized_generation_wall_seconds",**cold)
        base.dump(self.top/"replay.json",proof,self.verify)
        print(base.json.dumps(proof),flush=True)

    def measure(self,action,fd):
        proof=dict(cameras={},seconds=0.,calls=0)
        for cam in base.CAM:
            items=self.run_cam(cam,action,fd)
            proof["cameras"][cam]=self.camera_release(cam,items)
            proof["seconds"]+=sum(r["seconds"] for r in items.values())
            proof["calls"]+=len(items)
        return proof

    def additional(self,index,raw,four,action,fd):
        # Construct an independent one-frame cold process per camera.
        # Keep the existing four inputs, record the replay under another root
        # and require the exact same predicted RGB and recomposited source.
        cfg=SimpleNamespace(case=self.case,root=self.root,action="verify",stage="four")
        extra=Additional(cfg)
        extra.original_four=four
        extra.verify=self.verify
        extra.stage="replay"
        extra.driver=base.ab.DRIVER
        extra.top=self.top/("supplement_%03d_raw%03d"%(index+1,raw))
        old_times,old_new=base.TIMES["replay"],base.NEW["replay"]
        try:
            base.TIMES["replay"]=base.NEW["replay"]=[raw]
            return Replay.measure(extra,action,fd)
        finally:
            base.TIMES["replay"],base.NEW["replay"]=old_times,old_new


if __name__=="__main__":
    base.Session=Replay
    base.main()
