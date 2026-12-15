"""Explain cross-platform floating-point variation without changing exact same-host checks.

Print digests only on either host. The remote side consumes the actual
retained R01/R02 packets, while the local side independently rebuilds them.
Pass remote stdout as JSON on stdin with --compare to generate the receipt.
"""
import json
import sys
import full_state as f
from full_state import sha,digest,read,require,HERE


def rounded(x):
    if isinstance(x,list):return [rounded(v) for v in x]
    if isinstance(x,dict):return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,float):return round(x,6) or 0.
    return x


def hashes():
    s=f.Scene()
    result=dict(source=s.identity,code=sha(__file__))
    for branch in ("log","combined"):
        e=f.Episode(s,branch)
        series={}
        for i in range(199):
            if f.na.LOCAL:
                c,actions=e.step()
                w=c.read()
            else:
                row=read(HERE/"audit"/branch/f"{i:03d}.json")
                w,actions=row["frame"],row["actions"]
                require(digest(w)==row["state_sha"] and digest(actions)==row["action_sha"],"Changed audit")
            data=dict(world=w,actions=actions,actors=w["actors"],cameras=w["views"],
                      rigid_delta=w["anchor_edits"],roundoff=w["rig_error"])
            for k,v in data.items():
                series.setdefault(k,[]).append(digest(v))
                if k in ("world","actions"):
                    series.setdefault(k+"_6dp",[]).append(digest(rounded(v)))
        result[branch]={k:digest(v) for k,v in series.items()}
    return result


def compare(remote):
    require(f.na.LOCAL,"Compare on independent Windows reader")
    import schedule
    folder=schedule.CHECKS.parent/"gpu/checks"
    cpu=read(folder/"tri_full_state_cpu.json")
    tests=read(folder/"tri_full_state_tests.json")
    local=hashes()
    require(local["code"]==remote["code"] and local["source"]==remote["source"],"Source mismatch")
    result={}
    for branch in ("log","combined"):
        for host,doc in ((local,tests),(remote,cpu)):
            saved=doc["recovery"][branch]
            require(host[branch]["world"]==saved["states"] and host[branch]["actions"]==saved["actions"],
                    "Host did not reproduce actual audit")
        a,b=local[branch],remote[branch]
        diff=[k for k in sorted(a) if a[k]!=b[k]]
        require(not any(k.endswith("_6dp") for k in diff),"Physical disagreement across hosts")
        result[branch]=dict(steps=199,raw_sha_differences=diff,
                            shared_world_6dp=a["world_6dp"],shared_actions_6dp=a["actions_6dp"])
    data=dict(schema="scene065.full_state_portable.v1",verified=True,source=local["source"],
              code=local["code"],rounding="float fields to six decimal places only in this comparison",
              per_environment_exact=True,branches=result)
    (folder/"tri_full_state_portable.json").write_bytes(f.pack(data))
    print(data)


if __name__=="__main__":
    if "--compare" in sys.argv:compare(json.load(sys.stdin))
    else:print(json.dumps(hashes()))
