"""CPU dispatch checks and optional pixel-level GPU replay of the single-edit API."""
import argparse
from pathlib import Path
import hashlib
import json
from editor import Editor, HERE, CAMERAS, CHECKPOINT


class Recorder:
    checkpoint = CHECKPOINT

    def render(self, raw, cam, **params):
        return raw, cam, params


def read(p):
    return json.loads(p.read_bytes())


def main(root=None):
    assert __debug__
    no = Recorder()
    plans = ("minus", "speed", "plus")
    for plan in plans:
        path = HERE/(plan+".json")
        editor = Editor(path,renderer=no)
        for i,row in enumerate(read(path)["rows"]):
            for edit,expected in (
                (dict(speed=True),dict(actor="a9",move=row["a9_delta_map_m"])),
                (dict(delete="a7"),dict(actor="a7",remove=True)),
                (dict(right_m=1.),dict(shift=row["ego_right_map_m"])),
                ({},{})):
                views = editor.render(i,**edit)
                assert all(views[k] == (i,c,dict(layers=False,**expected)) for c,k in enumerate(CAMERAS))
    bad = [dict(delete=8),dict(delete="8"),dict(speed=True,right_m=1.),dict(delete="a7",speed=True),
           dict(right_m=float("nan")),dict(cameras=["front","front"]),dict(delete="a0")]
    for kwargs in bad:
        try:
            editor.render(70,**kwargs)
        except ValueError:
            continue
        raise AssertionError(kwargs)
    print("PASS",3*199*4*3,"dispatches",len(bad),"invalid inputs")
    if root is None:
        return
    editor = Editor()
    docs = {(case,k):read(root/"native"/case/k/"complete.json")
            for case in ("a7_delete","a9_speed","ego_right_1") for k in CAMERAS}
    samples=[]
    def confirm(raw,k,view,expected,method):
        digest=hashlib.sha256(view["rgb"].tobytes()).hexdigest()
        assert expected==digest and view["raw"]==raw and view["checkpoint"]==CHECKPOINT
        samples.append(dict(raw=raw,camera=k,method=method,sha256=digest))
    for raw in [119,0,103,28,198]:
        for case,edit in [("a7_delete",dict(delete="a7")),("a9_speed",dict(speed=True)),
                          ("ego_right_1",dict(right_m=1)),("original",{})]:
            for k,view in editor.render(raw,**edit).items():
                rec=docs["a9_speed" if not edit else case,k]["rows"][raw]
                confirm(raw,k,view,rec["rgb" if edit else "base"],case)
        for name in ("minus","plus"):
            alt=Editor(HERE/(name+".json"),renderer=editor.renderer)
            rec=read(root/"profiles"/name/"complete.json")["rows"][raw]
            confirm(raw,"front",alt.render(raw,cameras=("front",),speed=True)["front"],rec["rgb"],name)
    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    report=dict(checkpoint=CHECKPOINT,order=[119,0,103,28,198],count=len(samples),mismatches=0,rows=samples,
                code={k:sha(HERE/k) for k in ("editor.py","native.py","editor_check.py","speed.py",
                                               "speed.json","minus.json","plus.json")})
    assert len(samples)==70
    target=root/"metrics/editor_check.json"
    if target.exists():
        assert read(target)==report
    else:
        target.write_text(json.dumps(report,indent=1))
    print("MATCHED",len(samples),"GPU API outputs")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--gpu",type=Path)
    main(parser.parse_args().gpu)
