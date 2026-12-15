"""CPU-only review of the two dynamic-viewpoint trials. No changes to GPU workers."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import lateral_stills as still
from lateral_eval import HERE, read, sha, require, save

RUNS={"dynamic":("lateral_dit01","lat_dit01"),"warp":("lateral_warp02","lat_warp01")}


def finish(key,run,log):
    output=HERE/run
    inputs=output/"right025/front_left"
    report=output/"review"
    deadline=time.monotonic()+23000
    def wait(path):
        while not path.exists():
            if time.monotonic()>=deadline:
                raise TimeoutError(path)
            s=read(HERE/"logs"/log/"status.json")
            require(s["stage"]!="failed" and Path("/proc",str(s["pid"])).exists(),
                "Trial exited before "+str(path))
            time.sleep(12)
    p=output/"decision.json"
    wait(p)
    a=read(p)
    assessment=inputs/"evaluation"/(key+"_first.json")
    first=read(assessment)
    require(first["stats"]==a["stats"] and first["count"]==99 and
            first["raw"]==[0,98] and first["route"]==key and not a["visual_acceptance"],
            "Unexpected decision binding")
    still.collect(key,output)
    out=output/"pole_review"
    if not (out/"assessment.json").exists():
        subprocess.run([sys.executable,"-Bu","lateral_assess.py","--out",out,"--method",
            f"{key}={inputs}/0/formal/complete.json"],cwd=HERE,check=True)
    ev=read(out/"assessment.json")
    require(ev["rows"][4]["raw"]==58 and
           ev["rows"][4]["scores"][key]["sha256"]==sha(report/(key+"_058.png")),"Wrong image")
    doc=dict(method=key,code=sha(__file__),gate=sha(output/"gate.json"),
        first=sha(assessment),decision=sha(p),pole=sha(out/"assessment.json"),
        advanced=a["advance"],stats=a["stats"],visual_accepted=False)
    save(report/"first_summary.json",doc)
    print("reviewed first",key,doc,flush=True)
    if a["advance"]:
        q=inputs/"evaluation"/(key+"_full.json")
        wait(q)
        y=read(q)
        require(y["count"]==199 and y["raw"]==[0,198] and y["route"]==key and
            sha(inputs/"evaluation/media"/y["video"]["file"])==y["video"]["sha256"],"Clip missing")
        still.collect(key,output)
        save(report/"full_summary.json",dict(doc,full=sha(q),frames=199))
    print(time.strftime("%F %T"),"reviewed",key,flush=True)


if __name__=="__main__":
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="","CPU-only")
    key,=sys.argv[1:]
    finish(key,*RUNS[key])
