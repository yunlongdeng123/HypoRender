"""Give the cold 35K worker more time for its first request only."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from launch_study import checks, device, validated, read, sha
import range_probe
import run

stage = Path(sys.argv[1]).resolve()
d = range_probe.D
seal = read(d / "precheck.json")
assert checks() == seal
assert device()[1] >= 9000 and not (d / "range_ready.json").exists()
binding = read(d / "range_contract.json")
assert binding == dict(seal=sha(d / "precheck.json"),
                       sensor=sha(range_probe.J / "sensor/service.py"),
                       plan=sha(d / "range_probe.json"))
for model in ("sd", "vad", "uniad"):
    validated("image", model, stage / "image" / model, seal)
original_select = run.select.select
first_call = True
def cold_start_wait(readers, writers, errors, timeout):
    global first_call
    seconds = 1200 if first_call else timeout
    first_call = False
    return original_select(readers, writers, errors, seconds)
run.select = SimpleNamespace(select=cold_start_wait)
sys.argv = ["range_probe.py", "--render"]
range_probe.main()
