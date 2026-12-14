"""Measure how offline ReCam changes across controls with matched input frames."""
import argparse
import json
from pathlib import Path

import numpy as np

from compare_starts import case_data, image, read
from schedule import HERE, MODEL, require, sha


PAIRS = [
    ("creep05", "creep10", ((0,98),(99,130),(131,160),(161,198))),
    ("stop_back05", "stop_forward05", ((0,10),(11,79),(80,98),(99,198))),
    ("stop_back10", "stop_forward10", ((0,10),(11,79),(80,98),(99,198))),
    ("right025", "right05", ((0,20),(21,95),(96,98),(99,120),(121,198))),
    ("right05", "left05", ((0,20),(21,95),(96,98),(99,120),(121,198))),
]


def load_case(name):
    runs = HERE/"gpu_runs"
    finished = [p for p in runs.glob(name+"_full[0-9][0-9]") if (p/"recam_complete.json").is_file()]
    require(len(finished)==1 and finished[0].resolve()==finished[0],"Expected one complete ReCam run")
    root = finished[0]
    native, windows = case_data(name,root)
    joined = root/"outputs"/name/"front.json"
    frames = {}
    for start in (0,78):
        folder = root/"recam"/name/"front"/"native"/str(start)
        receipt = read(folder/"formal/complete.json")
        pair = folder/"inputs/pair.json"
        inputs = read(pair)
        identity = receipt["identity"]
        require(identity["pair_sha256"]==sha(pair) and Path(receipt["pair_path"])==pair and
                inputs["checkpoint_sha256"]==MODEL and inputs["raw_start"]==start and
                inputs["case"]==name and inputs["camera"]=="front" and len(inputs["rows"])==121,
                "Mismatched window")
        for j,row in enumerate(inputs["rows"]):
            raw = start+j
            require(row["raw"]==raw and row["source"]==row["condition"] and
                    row["key"]==windows[start][raw]["key"]==f"raw{raw:03d}", "Unmatched input")
            if start != (0 if raw < 99 else 78):
                continue
            frames[raw] = (native[raw]["rgb"],row["source"],windows[start][raw])
    require(sorted(frames)==list(range(199)), "Incomplete coverage")
    return frames,sha(joined)


def difference(a,b):
    diff = np.abs(image(a)-image(b))
    require((a["rgb_sha256"]==b["rgb_sha256"])==bool(not np.any(diff)), "RGB identity")
    return float(diff.mean())


def evaluate(pair):
    a,b,segments = pair
    left,first = load_case(a)
    right,second = load_case(b)
    measures = []
    for i in range(199):
        x,src,f = left[i]
        y,dst,g = right[i]
        before,after = difference(src,dst),difference(f,g)
        require(x!=y or before==0., "Preprocessing mismatch")
        measures.append((x==y,before,after))
    out = []
    for lo,hi in segments:
        sub = measures[lo:hi+1]
        native = sum(u[0] for u in sub)
        inputs,outputs = np.asarray([u[1:] for u in sub]).T
        out.append(dict(raw=[lo,hi],count=len(sub),native_equal=native,
                source_equal=int((inputs==0).sum()),output_equal=int((outputs==0).sum()),
                input_mae=round(float(inputs.mean()),6),output_mae=round(float(outputs.mean()),6),
                output_max=round(float(outputs.max()),6),peak_raw=int(outputs.argmax())+lo))
    return dict(cases=[a,b],joins=[first,second],segments=out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--through",type=int,default=len(PAIRS),choices=range(1,len(PAIRS)+1))
    args=p.parse_args()
    print(json.dumps(dict(checkpoint=MODEL,verified=True,script=sha(__file__),
                reader=sha(HERE/"compare_starts.py"),raw_cut=99,seed=0,steps_per_window=50,
                units="mean absolute difference, decoded 8-bit RGB, before video compression",
                pairs=[evaluate(pair) for pair in PAIRS[:args.through]]),allow_nan=False,indent=1))
