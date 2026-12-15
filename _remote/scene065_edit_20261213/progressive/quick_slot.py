"""Pause the existing coordinator only at the end of a named quick run."""
import os,sys,time,signal,subprocess
from pathlib import Path
from lateral_queue import info
from tri_series import LOG
from tri_run import HERE,read,save,require
def main(previous,key):
    out=LOG/key
    out.mkdir(exist_ok=False)
    prev=LOG/previous/"resume.json"
    d=read(prev)
    pid=d["parent"]
    identity=info(pid)
    require(identity and identity[0]==d["identity"] and b"tri_series.py" in identity[1] and b"tri_matrix01" in identity[1],"Wrong parent")
    def stop(*_):raise InterruptedError()
    signal.signal(signal.SIGTERM,stop)
    timeout=time.monotonic()+3600
    while not read(prev)["resumed"]:
        require(time.monotonic()<timeout,"Handoff expired")
        time.sleep(.005)
    require(info(pid)==identity,"Lost parent")
    try:
        os.kill(pid,signal.SIGSTOP)
        save(out/"resume.json",dict(parent=pid,identity=identity[0],resumed=False))
        time.sleep(.15)
        for child in Path(f"/proc/{pid}/task/{pid}/children").read_text().split():
            before=info(child)
            if before and b"tri_fast.py" in before[1]:
                print("draining",child,flush=True)
                while info(child)==before:
                    require(time.monotonic()<timeout+3600,"Drain timeout")
                    time.sleep(1)
        print("ready",flush=True)
        for i in range(6):
            go=out/f"go{i}.json"
            deadline=time.monotonic()+240
            while not go.exists() and time.monotonic()<deadline:time.sleep(.5)
            if not go.exists():break
            cmd=read(go)["args"]
            if not cmd:break
            require(cmd[0] in ("quick_qwen.py","lateral_quick.py","quick_clip_qwen.py","quick_sequence.py"),"Unexpected command")
            run=subprocess.run([sys.executable,"-Bu",*cmd],cwd=HERE)
            save(out/f"exit{i}.json",dict(returncode=run.returncode))
    finally:
        if info(pid)==identity:
            os.kill(pid,signal.SIGCONT)
            save(out/"resume.json",dict(parent=pid,identity=identity[0],resumed=True))
if __name__=="__main__":main(*sys.argv[1:])
