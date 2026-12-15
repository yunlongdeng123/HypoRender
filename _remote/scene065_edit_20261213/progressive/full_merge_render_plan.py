"""Emit only R15 absolute control poses and portable signatures on stdout.

Use the Windows scene-065 workspace. Redirect bytes directly to the independent
remote CPU probe's plan.json. No GPU or experiment files are created here.
"""
import sys
from pathlib import Path

import full_state as f
from full_state_portable import rounded
from full_actors_merge import Merge
from schedule import CHECKS,require,sha


def plan():
    src=CHECKS.parent/"gpu/checks/tri_full_actors.json"
    prior=f.read(src)
    root=Path(__file__).parent
    for name in ("full_actors_merge.py","full_state.py","full_state_cases.py","lane_change.py"):
        require(prior["script_sha256"][name]==sha(root/name),"Recheck R15 input")
    m=Merge()
    doc=dict(scene=m.s.identity,checkpoint=f.MODEL,reference=sha(src),cases={},
             code={k:sha(root/k) for k in ("full_state.py","full_state_cpu.py","full_state_observation.py",
                 "full_state_cases.py","full_state_portable.py","full_merge_render.py")})
    for branch in ("blocked","yield"):
        reference=prior["R15"]["branches"][branch]
        hashes=[]
        rows=[]
        for i in range(199):
            commit=m.commit(branch,i)
            hashes.append(commit.sha256)
            w=commit.read()
            poses={k:v["pose"] for k,v in w["actors"].items() if v["source"]=="controlled"}
            require(not w["deleted"] and set(poses)<=set(("ego","a9","a20","a3")),"Unbound commands")
            rows.append(dict(raw=i,controlled=poses,digest_6dp=f.digest(rounded(w)),label=reference["rows"][i][:3]))
        require(f.digest(hashes)==reference["hashes_sha256"],"State drift against R15 trajectory")
        doc["cases"][branch]=dict(reference=f.digest(hashes),rows=rows)
    return doc


if __name__=="__main__":
    sys.stdout.buffer.write(f.pack(plan()))
