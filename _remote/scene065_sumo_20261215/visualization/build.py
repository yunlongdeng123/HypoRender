"""Build a portable, dependency-free replay without a web server or network access."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).absolute().parent


def validate(data):
    assert data["lines"] and data["cases"] and data["meta"]
    ids = set()
    for line in data["lines"]:
        assert line["kind"] in ("route", "source", "edge", "lane", "cross", "white", "yellow", "dash")
        assert len(line["points"]) >= 2
        assert all(len(p) == 2 and all(math.isfinite(n) for n in p) for p in line["points"])
    assert any(line["kind"] == "route" for line in data["lines"])
    for run in data["cases"]:
        name = run["id"]
        assert name and name not in ids and run["label"]
        ids.add(name)
        actors = set(run["actors"])
        assert len(actors) == len(run["actors"]) and {"ego", "a9"} <= actors, name
        assert actors <= {"a9", "a3", "a20", "a0", "ego"}, name
        assert len(run["frames"]) > 1 and run["frames"][0]["t"] == 0
        previous = -1
        for frame in run["frames"]:
            assert previous < frame["t"] and set(frame["cars"]) == set(run["actors"]), name
            previous = frame["t"]
            for key in ("front", "rear"):
                assert frame[key] is None or math.isfinite(frame[key])
            assert "phase" in frame and "ego_mode" in frame and "signal" in frame
            for alias, car in frame["cars"].items():
                for key in ("x", "y", "yaw", "length", "width", "s", "v", "a", "vLat"):
                    assert math.isfinite(car[key]), (name, alias, key)
                if alias == "a3" and "signals" in car:
                    assert bool(car["signals"] & 2) == bool(frame["signal"])
                assert "lane" in car and "source" in car
                assert car["lead"] is None or car["lead"] in actors - {alias}
                assert (car["gap"] is None) == (car["lead"] is None)
                assert car["gap"] is None or math.isfinite(car["gap"])
                assert car["length"] > 0 and car["width"] > 0
        for e in run["events"]:
            assert 0 <= e["t"] <= previous + 1e-6 and e["kind"]
        hit = run.get("contact")
        if hit:
            assert abs(hit["t"] - previous) <= .0011

    assert data["presets"]
    for preset in data["presets"]:
        pair = {preset["left"], preset["right"]}
        assert len(pair) == 2 and pair <= ids, preset
        records = [c for c in data["cases"] if c["id"] in pair]
        assert any(preset["actor"] in c["actors"] for c in records), preset
        assert 0 <= preset["t"] <= max(c["frames"][-1]["t"] for c in records), preset


def build(run, destination):
    source = (run / "viewer.json").read_bytes()
    data = json.loads(source)
    validate(data)
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    payload = payload.replace("&", r"\u0026").replace("<", r"\u003c").replace(">", r"\u003e")
    html = (HERE / "template.html").read_text(encoding="utf8")
    for key, value in [
        ("__STYLE__", (HERE / "style.css").read_text(encoding="utf8")),
        ("__APP__", (HERE / "app.js").read_text(encoding="utf8")),
        ("__SHA__", hashlib.sha256(source).hexdigest()),
        ("__DATA__", payload),
    ]:
        assert html.count(key) == 1
        html = html.replace(key, value)
    destination.parent.mkdir(exist_ok=True, parents=True)
    destination.write_bytes(html.encode("utf8"))
    print(json.dumps(dict(cases=len(data["cases"]), states=sum(len(c["frames"]) for c in data["cases"]),
                          html_bytes=destination.stat().st_size, sha256=hashlib.sha256(destination.read_bytes()).hexdigest())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("html", type=Path)
    args = parser.parse_args()
    build(args.run, args.html)
