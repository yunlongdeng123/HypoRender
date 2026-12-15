"""Independent CPU cold readback of representative R11 observations and SSD outputs."""
import time

from full_vision_loop import HERE, Plans, Observation, Client, world, camera, sha, read, cpu, digest


if __name__ == "__main__":
    start = time.monotonic()
    trials = []
    p = Plans()
    with Observation(p.s) as io:
        for branch, delay, end in (("brake", 0, 2), ("brake", 0, 58), ("brake", 6, 65), ("base", 3, 63)):
            root = HERE/branch/str(delay)
            entry = read(root.parent/"binding.json")
            assert entry["scene"] == p.s.identity and io.binding == entry["binding"]
            client = Client(0)
            rows = []
            try:
                assert client.meta == entry["policy"]
                for j in range(end-2, end+1):
                    raw = read(root/f"raw{j:03}.json")
                    command = read(root/f"raw{j+delay:03}.json")
                    tx = world(p, branch, j, raw["shift_m"])
                    data, obs = camera(io, tx)
                    assert obs == raw["observation"] and command["received"]["input_raw"] == j
                    out = client.push(j, data, obs["rgb"])
                    assert out["rgb"] == command["received"]["rgb"]
                    assert out["detections"] == command["received"]["detections"]
                    rows.append(dict(raw=j, input_step=j+delay, sensor=digest(obs), rgb=obs["rgb"],
                                     detections=digest(out["detections"])))
                # Third consecutive measurement has complete median-filter memory.
                assert out["policy"] == command["received"]["policy"]
                trials.append(dict(branch=branch, delay=delay, views=rows, tail_policy=digest(out["policy"])))
            finally:
                client.close()
    results = dict(verified=True, mode="fresh processes, three observations per detector, final action",
                   binding=sha(HERE/"brake/binding.json"), script=sha(__file__),
                   rendered_triples=sum(len(row["views"]) for row in trials),
                   trials=trials, elapsed_s=time.monotonic()-start)
    path = HERE/"cold.json"
    cpu.put(path,results)
    print(sha(path),results["elapsed_s"],flush=True)
