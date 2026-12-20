"""Run from the VAD adapter directory on the prepared server."""
from pathlib import Path
import sys, resource, json, time, warnings
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
cv2.setNumThreads(1)
import observation
import adapter
warnings.simplefilter("ignore")
start=time.monotonic()
p=adapter.build('cpu')
print(p.audit,flush=True)
rec=dict(**p.audit, device="cpu", load_s=time.monotonic()-start, frames=[])
for raw in [int(x) for x in sys.argv[1:]] or [70]:
    t=time.monotonic()
    xy=p.predict_action(*observation.load(raw))
    rec['frames'].append(dict(raw=raw, seconds=time.monotonic()-t, ego_xy=xy.tolist(),
                              peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    print(rec['frames'][-1],flush=True)
Path('probe.json').write_text(json.dumps(rec,indent=2)+'\n')
