"""Cold guard readback and explicit RGB-loss diagnostic. No actuator or state changes.

After three original observations the detector receives three black frames and
one restored real observation. This exercises short memory and fallback, without
claiming a physical rollout under sensor failure.
"""
import hashlib
import json
import subprocess
from full_vision_loop import HERE, VIS, Plans, Observation, cpu, camera, world, read, sha, digest, MODEL_SHA
from full_vision_guard import TimeBuffer


def send(client, agent, body):
    assert len(body)==3*480*320*3
    client.stdin.write(body)
    client.stdin.flush()
    response=json.loads(client.stdout.readline())
    each=len(body)//3
    assert response["rgb"]==[hashlib.sha256(body[k*each:(k+1)*each]).hexdigest() for k in range(3)]
    assert agent.act(response["detections"])==response["policy"]
    return response


def trial(p, io, branch, delay, end):
    folder=HERE/f"trial_buffer_{branch}_{delay}"
    binder=read(folder/"binding.json")
    assert binder["binding"]==io.binding and binder["detector"]["weights"]==MODEL_SHA
    agent=TimeBuffer()
    proc=subprocess.Popen([str(VIS), "-Bu", str(HERE/"full_vision_trial.py"), "buffer", "detector"],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=HERE)
    samples=[]
    try:
        assert json.loads(proc.stdout.readline())==binder["detector"]
        for j in range(end-2,end+1):
            local=read(folder/f"raw{j:03}.json")
            target=read(folder/f"raw{j+delay:03}.json")["received"]
            tx=world(p,branch,j,local["shift_m"])
            body, sample=camera(io,tx)
            assert sample==local["observation"]
            value=send(proc,agent,body)
            assert target["input_raw"]==j and value["rgb"]==target["rgb"] and value["detections"]==target["detections"]
            samples.append(dict(raw=j, received_at=j+delay, sha256=digest(sample), detector_sha256=digest(value["detections"])))
        assert target["policy"]==value["policy"] and value["policy"]["reason"]=="follow"
        lost=[]
        for _ in range(3):
            lost.append(send(proc,agent,bytes(len(body)))["policy"])
        assert [a["reason"] for a in lost]==["short_memory","short_memory","degraded_stop"]
        assert lost[-1]["target_mps"]==0.0
        restored=send(proc,agent,body)
        assert restored["detections"]==value["detections"] and restored["rgb"]==value["rgb"]
        assert restored["policy"]["reason"]=="follow" and restored["policy"]["misses"]==0
        return dict(branch=branch, delay=delay, samples=samples, final_actual_target_mps=value["policy"]["target_mps"],
                    fallback_target_mps=[a["target_mps"] for a in lost], restored_target_mps=restored["policy"]["target_mps"])
    finally:
        proc.stdin.close()
        assert proc.wait(timeout=30)==0


if __name__=="__main__":
    p=Plans()
    with Observation(p.s) as io:
        rows=[trial(p,io,key,d,raw) for key,d,raw in (
            ("brake",0,54), ("brake",3,69), ("brake",6,84), ("base",3,60))]
    out=HERE/"guard_cold.json"
    cpu.put(out,dict(verified=True, tests=rows, source=sha(__file__),
        code={name:sha(HERE/name) for name in ("full_vision_rgb.py","full_vision_trial.py","full_vision_guard.py")},
        rendered_triples=12, black_triples=12, replayed_triples=4,
        failure_sequence=["short_memory","short_memory","degraded_stop"],
        scope="Offline sensor fault only. No trajectory changes or closed-loop safety claim."))
    print(sha(out),flush=True)
