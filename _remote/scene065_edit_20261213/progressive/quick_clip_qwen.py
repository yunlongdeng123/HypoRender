"""Run only the 16 missing Qwen stills after the matched centre-crop review."""
import os,sys
S1="/root/autodl-tmp/envs/drivingeditor/bin/python"
if __name__=="__main__" and sys.executable!=S1:
    os.execv(S1,[S1,"-Bu",*sys.argv])
from quick_qwen import HERE,MODEL,prior,speed,read,save,sha,require,LEASE,q,shutil
def main():
    test=read(HERE/"quick06/complete.json")
    require(test["checkpoint"]==MODEL and len(test["rows"])==20 and
        all(t["mae_photo"]<17 and t["correlation"]>.78 for t in test["rows"] if t["role"]=="reference"),"Short control")
    top=HERE/"quick_qwen_clip01"
    proof=top/"static/complete.json"
    require(sha(proof)=="920ec89f54be96a11752e5e802b663eff046081d697e469597127b005c1e6e3a","Input binding")
    data=read(proof)
    out=top/"pred"
    out.mkdir(exist_ok=True)
    base,_,_=prior.template()
    base.update(references={"static":"static_reference.png"},jobs=[])
    ref=data["reference"]
    require(sha(ref)==data["reference_sha256"] and data["reference_raw"]==70,"Fixed reference")
    shutil.copyfile(ref,out/"static_reference.png")
    for raw in range(48,65):
        if raw==58:continue
        row,=[r for r in data["rows"] if r["raw"]==raw]
        inp=row["primary"]
        require(sha(inp)==row["sha256"],"Primary")
        primary=f"static_{raw:03d}.png"
        shutil.copyfile(inp,out/primary)
        base["jobs"].append(dict(group="C",window=f"static{raw}",raw=raw,layer="static",primary=primary,prompt=data["prompt"],
            output=f"groups/C/static/raw{raw:03d}.png",bypass=None,
            new_source_binding=dict(camera="front_left",fixed_reference_sha256=sha(ref),input_sha256=sha(inp),proof=sha(proof))))
    session=out/"session"
    session.mkdir()
    save(out/"manifest.json",base)
    save(out/"prepared.json",dict(manifest_sha256=sha(out/"manifest.json"),driver=sha(__file__)))
    speed.DRIVER=HERE/"tri_qwen_kernel.py"
    with LEASE.open("rb") as lease:
        q.lock(lease)
        speed.invoke(out,len(base["jobs"]),session)
if __name__=="__main__":main()
