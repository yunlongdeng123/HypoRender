"""Screen WOD Perception clips with public WaymoQA scene-level metadata.

Run with Python 3.9+ from the project root. Only the selected metadata are
written. A local text mirror may be supplied instead of the pinned URLs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[2]
QA = "heesangh/D3VL-and-WaymoQA"
REV = "3f6d8403c7066cc366e151420ada31fddcbba5ab"
LIST = "ziyc/drivestudio/e59bda4fa681f829dbb1d65f0de582b0f633c450/data/waymo_train_list.txt"
TRAIN = f"{QA}/{REV}/train.jsonl"
TEST = f"{QA}/{REV}/test.jsonl"
SOURCE = "https://raw.githubusercontent.com/"
PINS = {
    LIST: "b2324162d66db054e17571a31fd28c59b9c6eba9",
    TRAIN: "12f6bc8f8207f9efbfbc28fdc6182b7c9c6cdc9b",
    TEST: "178948ae44fbe5fe69a28bf50e98d0137ec8b57c",
}
# Representative 1-based lines in the pinned train split define the question
# dictionary. Match by question across both files, never by scene order.
QUESTION_ROWS = {
    "weather": 57, "light": 8, "stop_sign": 155, "traffic_signal": 74,
    "pedestrian": 11, "ped_crosswalk": 28, "ped_motion": 17,
    "ped_in_ego_path": 77, "ego_deceleration": 55, "moving_lead_2_lengths": 16,
    "same_dir_vehicle": 9, "significant_risk": 137, "risk_object": 80,
    "mitigation": 47, "advice": 15,
}
BASIC = {
    "pedestrian": "yes", "ped_motion": "yes", "ped_in_ego_path": "yes",
    "ped_crosswalk": "yes", "ego_deceleration": "yes", "moving_lead_2_lengths": "no",
    "significant_risk": "yes", "risk_object": "pedestrians", "light": "day",
}
PREFERRED = {"same_dir_vehicle": "no", "traffic_signal": "no", "weather": "clear"}
STRICT = {"stop_sign": "no", "mitigation": "yes"}
CONTEXT = re.compile(r"segment-(\d+_\d+_\d+_\d+_\d+)_with_camera_labels")


def source(name, mirror):
    if mirror:
        data = (mirror / Path(name).name).read_bytes()
    else:
        with urlopen(SOURCE + name, timeout=50) as response:
            data = response.read(12_000_000)
    git_blob = hashlib.sha1(b"blob %d\x00" % len(data) + data).hexdigest()
    if git_blob != PINS[name]:
        raise ValueError(f"Unexpected metadata version for {name}: {git_blob}")
    return data.decode("utf8").splitlines()


def parse(lines, by_question):
    scenes = {}
    for i, line in enumerate(lines, 1):
        obj = json.loads(line)
        key = by_question.get(obj["question"].strip())
        if not key:
            continue
        context = CONTEXT.match(obj["video"]).group(1)
        entry = scenes.setdefault(context, {"labels": {}, "lines": {}})
        if key in entry["labels"]:
            raise ValueError((context, key, i))
        entry["labels"][key] = obj["answer"].strip().lower()
        entry["lines"][key] = i
    if any(s["labels"].keys() != QUESTION_ROWS.keys() for s in scenes.values()):
        raise ValueError("A scene is missing one or more screening annotations")
    return scenes


def matches(labels, conditions):
    return all(labels[k] == value for k, value in conditions.items())


def level(labels):
    if not matches(labels, BASIC):
        return 0
    if not matches(labels, PREFERRED):
        return 1
    if not matches(labels, STRICT) or labels["advice"] not in {"stop immediately", "slow down"}:
        return 2
    return 3


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mirror", type=Path, help="Directory containing the three pinned text files")
    p.add_argument("--aliases", type=Path,
                   default=PROJECT / "context/reference_actor_candidates/actor_aliases.csv")
    p.add_argument("--out", type=Path, default=ROOT / "candidates.json")
    args = p.parse_args()
    index = {CONTEXT.fullmatch(s).group(1): i for i, s in enumerate(source(LIST, args.mirror))}
    lines = source(TRAIN, args.mirror)
    by_question = {json.loads(lines[i - 1])["question"].strip(): k for k, i in QUESTION_ROWS.items()}
    train = parse(lines, by_question)
    test = parse(source(TEST, args.mirror), by_question)
    if train.keys() - index.keys() or test.keys() & index.keys():
        raise ValueError("QA training and testing split alignment failed")
    if args.aliases.is_file():
        with args.aliases.open(encoding="utf-8-sig", newline="") as fp:
            actors = {r["scene_key"]: r["context_id"] for r in csv.DictReader(fp)}
    else:
        # A lightweight checkout can reuse the list of context keys from the
        # previous result. Recompute all QA labels from the pinned source.
        previous = json.loads((ROOT / "candidates.json").read_text(encoding="utf8"))
        actors = {r["scene"]: r["context"] for r in previous["local_crosscheck"]}
    local = []
    for scene, key in sorted(actors.items()):
        row = {"scene": scene, "context": key, "qa_split": None}
        if key in train:
            if scene != "waymo-train-%03d" % index[key]:
                raise ValueError("Mismatched project scene index")
            row.update(qa_split="train", ped_in_ego_path=train[key]["labels"]["ped_in_ego_path"])
        elif key in test:
            row.update(qa_split="test", ped_in_ego_path=test[key]["labels"]["ped_in_ego_path"])
        local.append(row)
    candidates = []
    for context, record in train.items():
        tier = level(record["labels"])
        if tier:
            candidates.append(dict(scene="waymo-train-%03d" % index[context], split="training",
                                   context=context, tier=tier, **record))
    candidates.sort(key=lambda c: (-c["tier"], c["labels"]["mitigation"] != "yes", c["scene"]))
    counts = dict(listed_training=len(index), annotated_training=len(train),
                  excluded_test=len(test), basic=len(candidates),
                  preferred=sum(c["tier"] >= 2 for c in candidates),
                  strict=sum(c["tier"] == 3 for c in candidates),
                  local=len(local), local_annotated=sum(bool(r["qa_split"]) for r in local))
    out = dict(dataset="Waymo Perception v1.4.3", evidence="scene_metadata_only",
               source={SOURCE + name: pin for name, pin in PINS.items()},
               training_qa=f"https://github.com/{QA}/blob/{REV}/train.jsonl",
               line_numbers="1-based", scene_numbers="DriveStudio 0-based",
               validation_coverage="not published by WaymoQA",
               test_use="check ID overlap only", same_instant_confirmed=False,
               visibility_confirmed=False, ego_contact_confirmed=False,
               tiers=[BASIC, PREFERRED, {**STRICT, "advice": ["stop immediately", "slow down"]}],
               counts=counts, local_crosscheck=local, candidates=candidates)
    args.out.write_bytes((json.dumps(out, indent=2, ensure_ascii=False) + "\n").encode())
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
