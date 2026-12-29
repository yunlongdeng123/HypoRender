"""Materialize an isolated, reproducible run tree from the frozen B6 control."""
from pathlib import Path
import hashlib
import json
import re
import subprocess

HERE = Path(__file__).resolve().parent
CONTROL = HERE.parent / "s1_vehicle_b6_20261229"
TARGET = HERE.parent / "s1_vehicle_guarded_20261230"
JOB = Path("/root/autodl-tmp/_wsjob") / TARGET.name
TEMPLATES = """actor_scale.py design.json eval_lr.py extend/child.py extend/driver.py
finish.py grid_audit.py launch.py overlap.py position_lr.py post10.sh post5.sh
preflight.py queue.sh receipt.py rescue_road.py score/bridge.py score/cpu.sh
score/dual.py score/fixed_pair.py score/summary.py screen.py screen10.py seal.py
stage_geometry.py staged.py tail_actor.py whole.py""".split()
PIN = "51fd2b30262c6c9348d882c56d3de36bd21a6e326b1ff70a85e44a88053e333d"
POLICY = ("growth.py", "observations.py", "observations.json")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(old)
    return text.replace(old, new)


def bind(text):
    text = text.replace(CONTROL.name, TARGET.name).replace("U05", "V05").replace("U10", "V10")
    text = text.replace("U%02d", "V%02d").replace("'ZLU'", "'ZLV'")
    return re.sub(r"\bU\b", "V", text)


def instrument(text):
    text = once(text, "    lineage.install(tr,'B6',out)", """    lineage.install(tr,'B6',out)
    import growth
    growth.install(tr,out)
    assert tr.native.densify._guarded""")
    return text


def generate():
    raw = {name: (CONTROL/name).read_bytes() for name in TEMPLATES}
    manifest = "".join(sha(raw[n])+"  "+n+"\n" for n in sorted(raw))
    assert sha(manifest.encode()) == PIN
    files = {name: bind(data.decode()) for name, data in raw.items()}
    for name in POLICY:
        files[name] = (HERE/name).read_text()
    policy = {n: sha(files[n].encode()) for n in POLICY}
    design = json.loads(files["design.json"])
    design.update(arm="B6-guarded", parent_template=PIN, growth_sources=policy,
                  direct_control="B6", changes=[
                      "Keep B6 RGB transition at 500 after the first 480 training views.",
                      "Reset dynamic topology evidence at 500. Require a nonzero 960 RGB screen gradient, native visibility and spatial confidence.",
                      "Admit parents with at least two observations and two independent vehicle identity instants in the window.",
                      "Reserve old rows against splitting. Allocate at most the available net slots before proposing births."
                  ])
    design["audit"].append("Log raw, repeated, eligible, admitted and split counts. No global capacity eviction.")
    files["design.json"] = json.dumps(design, indent=2)+"\n"
    text = instrument(files["launch.py"])
    text = text.replace("spec['arm']=='B6'", "spec['arm']=='B6-guarded'")
    text = text.replace('dict(arm="B6",', 'dict(arm="B6-guarded",')
    text = once(text, "    meta=spec['baseline_sha256']", """    for name, digest in spec['growth_sources'].items():
        assert sha(B/name)==digest
        files.append(B/name)
    meta=spec['baseline_sha256']""")
    files["launch.py"] = text
    text = instrument(files["extend/child.py"])
    text = once(text, "upstream=pin,early_sha=", "upstream=pin,growth=growth.source_pins(),early_sha=")
    text = once(text, "    ns=dict(__name__=", "    import growth\n    ns=dict(growth=growth,__name__=")
    files["extend/child.py"] = text.replace("arm='B6',first_960=", "arm='B6-guarded',first_960=")
    text = files["extend/driver.py"].replace("['arm']=='B6'", "['arm']=='B6-guarded'")
    text = once(text, "    local.extend([*touched.values()", """    for name,digest in cpu['sources']['growth'].items():
        assert sha(B/name)==digest==extra[str(B/name)]
        local.append(B/name)
    local.extend([*touched.values()""")
    text = once(text, "    aux.append(r/'hires.json')", "    aux.extend([r/'hires.json', r/'growth_binding.json'])")
    files["extend/driver.py"] = text
    text = files["grid_audit.py"].replace("marker['arm']=='B6'", "marker['arm']=='B6-guarded'")
    text = once(text, "    assert g['qualified']==event", """    a=s['growth_policy']
    assert a['method']=='B6-guarded' and a['last']==i and a['first']==(500 if i==600 else max(500,i-99))
    if not g['partial_after_restore']:
        pre=s['pre_budget_rgb']
        for n, lo, gain, lost in zip(a['raw_qualified'], pre['no_rgb'], pre['gained'], pre['lost']):
            assert n==lo+gain-lost and 0<=gain<=n and 0<=lost<=lo
    assert a['actors']==g['actors'] and a['selected']==g['qualified']
    assert a['room']==event['cap']-event['before'] and sum(a['selected'])<=a['room']
    assert a['split']==topo['split'] and event['after']<=event['before']+sum(a['selected'])
    assert z['retired'][2]==0
    for j, n in enumerate(a['selected']):
        assert a['raw_qualified'][j]>=a['repeated'][j]>=a['eligible'][j]>=n
        assert a['distinct_raw'][j]>=2 or n==0
        assert a['split'][j]<=max(0,topo['before'][j]-8)
    assert g['qualified']==event""")
    text = once(text, "0<sum(g['observed_hr_denominator'])<event['denominator']",
                "0<sum(g['observed_hr_denominator'])==event['denominator']")
    text = once(text, "            assert (f['denominator']<=600).all()", """            assert (f['denominator']>=2).all()
            assert (f['denominator']<=101).all()""")
    text = once(text, "    cap={r['step']", """    from growth import source_pins
    bind=read(p/'growth_binding.json')
    assert bind['method']=='B6-guarded' and bind['sources']==source_pins()
    cap={r['step']""")
    files["grid_audit.py"] = text
    for name in ("receipt.py", "finish.py"):
        files[name] = files[name].replace("arm='B6'", "arm='B6-guarded'")
    files["seal.py"] = once(files["seal.py"], "    for name in ('early_rgb.py'", """    paths.extend([B/'growth.py',B/'observations.py',B/'observations.json'])
    paths.extend(folder.glob('*/growth_binding.json'))
    for name in ('early_rgb.py'""")
    for name in ("rescue_road.py", "whole.py"):
        files[name] = once(files[name], sha(raw["score/fixed_pair.py"]), sha(files["score/fixed_pair.py"].encode()))
    files["preflight.py"] = files["preflight.py"].replace("B6 native", "B6-guarded native")
    for name, source in files.items():
        if name.endswith(".py"):
            compile(source, name, "exec")
        elif name.endswith(".sh"):
            subprocess.run(["bash", "-n"], input=source.encode(), check=True)
    return files


def main():
    assert __debug__ and TARGET.resolve()==TARGET and JOB.resolve()==JOB
    files = generate()
    frozen = (JOB/"ready.json").exists() or (JOB/"test").exists() or (TARGET/"frozen.json").exists()
    for name, text in files.items():
        p = TARGET/name
        if p.resolve()!=p:
            raise ValueError(p)
        if p.is_file() and p.read_text()==text:
            continue
        if frozen:
            raise RuntimeError(f"Candidate is frozen: {p}")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    JOB.mkdir(exist_ok=True)
    print(TARGET, len(files), sha(files["design.json"].encode()))


if __name__ == "__main__":
    main()
