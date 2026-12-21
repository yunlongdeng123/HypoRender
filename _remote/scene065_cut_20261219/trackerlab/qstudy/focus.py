"""Full-history VAD at raw075. Rebuild the exact prefix on the CPU."""
import sys
import re
import paired as p


def main(device, model, label):
    assert __debug__ and (device,model) == ("cpu","vad") and re.fullmatch("[a-zA-Z0-9_-]+", label)
    inputs = p.ROOT/"inputs.json"
    prep = p.read(inputs)
    assert prep == p.inventory()
    arms = dict(prep["cases"]["75"])
    del arms["native_front"]
    output = p.ROOT / "runs" / label / model
    output.mkdir(parents=True, exist_ok=False)
    from runtime import Policy, torch
    policy = Policy(model,device)
    assert policy.weight == p.read(p.T/"diag/precheck.json")["weights"][model]["sha256"]
    torch.set_num_threads(2)
    result = p.replay(policy, {"75":arms}, 0, [75], output, device)
    assert result["forwards"] == 21
    result.update(inputs_sha256=p.sha(inputs), mode="focus", driver=p.sha(p.Path(__file__)),
                  boot=p.Path("/proc/sys/kernel/random/boot_id").read_text().strip())
    p.write(output/"complete.json",result)


if __name__ == "__main__":
    main(*sys.argv[1:])
