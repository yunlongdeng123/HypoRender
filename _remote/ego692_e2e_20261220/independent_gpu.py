"""Replay saved ego plans with a scalar integrator and analytic rectangle distances.

No policy, inference runtime, project scoring module, or external geometry library
is imported. A failed comparison exits nonzero. Relative roots refer to the cwd.
"""
import argparse
import bisect
import cmath
import hashlib
import json
import math
from pathlib import Path


BASE = Path(__file__).resolve().parent
MODELS = ('stp3', 'uniad', 'vad', 'sparsedrive')
PED = '9tWcSOmR5vZDNsHHEMTrJA'
SOURCE = '91bf81400a984c1c9379e9991026699aca99659d51550e95ecc8a2851ad00be8'
TOL = 5.001e-5  # reference distances, controls and positions are rounded to 4 decimals


def require(condition, why):
    if not condition:
        raise ValueError(why)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def axis(angle):
    return cmath.rect(1, angle)


def gap(a, b):
    """A box is (complex center, unit heading, half-length, half-width)."""
    def outside(u, v):
        origin, rot, x, y = u
        # Transform all four corners of v into u's local coordinate system.
        c = (v[0] - origin) * rot.conjugate()
        h = v[1] * rot.conjugate()
        dx, dy = v[2] * h, v[3] * h * 1j
        corners = (c + dx + dy, c + dx - dy, c - dx + dy, c - dx - dy)
        separated = (abs(c.real) > x + abs(dx.real) + abs(dy.real) or
                     abs(c.imag) > y + abs(dx.imag) + abs(dy.imag))
        dist = min(math.hypot(max(0., abs(z.real) - x), max(0., abs(z.imag) - y))
                   for z in corners)
        return separated, dist
    sep_a, da = outside(a, b)
    sep_b, db = outside(b, a)
    return min(da, db) if sep_a or sep_b else 0.


def integrate(v, plan):
    """Return state at t=0 and after every 10 ms. No cumulative velocity formula."""
    loc, yaw = 0j, 0.
    states, commands = [(loc, yaw, v)], []
    acceleration, turn = 0., 0.
    for tick in range(300):
        if tick == 3 or tick > 0 and tick % 50 == 0:
            target = plan[tick // 50]
            body = (target - loc) * axis(-yaw)
            seconds = (50 - tick % 50) * .01
            acceleration = max(-6., min(3., 2 * (body.real / seconds - v) / seconds))
            turn = (math.atan(5.6 * body.imag / max(4., abs(body)**2))
                    if body.real > 0 else 0.)
            turn = max(-.45, min(.45, turn))
            commands.append((acceleration, turn))
        speed = max(0., v + .01 * acceleration)
        distance = (v + speed) / 200
        angle = distance * math.tan(turn) / 2.8
        loc += distance * axis(yaw + angle / 2)
        yaw += angle
        v = speed
        states.append((loc, yaw, v))
    return states, commands


def context(raw, packet, times, rows):
    state = packet['state']
    # First column of the body-to-world matrix, intrinsic rotations X, Y, Z.
    a, b, c = state['ego_rot']
    x = math.cos(c) * math.cos(b)
    y = math.sin(c) * math.cos(a) + math.sin(a) * math.sin(b) * math.cos(c)
    z = math.sin(c) * math.sin(a) - math.cos(a) * math.sin(b) * math.cos(c)
    v = max(0., sum(i*j for i, j in zip((x,y,z), state['linear_velocity'])))
    inv_heading = complex(x, -y) / math.hypot(x,y)
    origin = complex(*state['ego_pos'][:2])
    t0 = state['current_timestamp'] - rows[0]['us'] * 1e-6
    require(abs(t0 - times[raw] - packet['age_s']['FRONT']) < 2e-6, 'anchor time')
    people = []
    for tick in range(301):
        t = t0 + tick / 100
        j = bisect.bisect_right(times, t)
        require(0 < j < len(times), 'no extrapolation')
        u = (t-times[j-1])/(times[j]-times[j-1])
        p, q = [rows[i]['objects'][PED]['box'] for i in (j-1,j)]
        px, py, pz, _, length, width, height = [l+u*(r-l) for l,r in zip(p,q)]
        require(abs(pz - state['ego_pos'][2] - .9) < .9 + .5*height, 'vertical overlap')
        phi = p[3] + u * math.remainder(q[3]-p[3], math.tau)
        people.append(((complex(px,py)-origin)*inv_heading,
                       axis(phi)*inv_heading, length/2, width/2))
    return v, people


def measure(states, people):
    distances = []
    for (loc, theta, _), person in zip(states, people):
        heading = axis(theta)
        car = (loc + 1.458*heading, heading, 2.612, 1.025)
        distances.append(gap(car, person))
    first = next((i/100 for i,d in enumerate(distances) if d == 0.), None)
    return min(distances), first


def check_step(step, ref, v, people):
    raw = step['raw']
    plan = [complex(*pt)-.943713 for pt in step['native']]
    require(len(plan) == len(step['xy']) == 6 and
            all(abs(pt-complex(*xy)) < 1e-6 for pt,xy in zip(plan,step['xy'])), 'plan origin')
    states, cmds = integrate(v, plan)
    d, first = measure(states, people)
    b = ref['bounded']
    errors = [abs(loc-pt) for (loc,_,_),pt in zip(states[50::50], plan)]
    delta = max(abs(d-b['min_gap']), abs(errors[0]-b['first_error']),
                abs(sum(errors)/6-b['tracking_error']), abs(states[-1][2]-b['end_speed']))
    require(len(b['poses']) == 31 and len(b['control']) == 6, 'sample count')
    for (pos,h,_), (rx,ry,rh) in zip(states[::10],b['poses']):
        delta = max(delta, abs(pos.real-rx), abs(pos.imag-ry), abs(h-rh))
    for (a,w), (a_ref,w_ref) in zip(cmds,b['control']):
        delta = max(delta, abs(a-a_ref), abs(w-w_ref))
    require(delta < TOL and first == b['contact_s'],
            f"raw{raw:03d}: max error {delta}, first contact {first} vs {b['contact_s']}")
    return dict(raw=raw, min_gap_m=round(d,7), first_contact_s=first,
                end_forward_m=round(states[-1][0].real,7), max_abs_rounded_delta=delta)


def audit(root, names, base=BASE):
    clock = read(base/'clocks.json')
    source = base.parent/'ego_ped_search_20261220/t692/tracks.json'
    data = read(source)
    times, rows = clock['front_s'], data['frames']
    require(clock['source']==data['sha256']==SOURCE and len(times)==len(rows)==198,
            'wrong source or length')
    require(all(y>x for x,y in zip(times,times[1:])), 'non-monotonic clock')
    cache, outputs = {}, []
    for name in names:
        folder = root/name
        receipt = read(folder/'result.json')
        groups = [('probe', [70,80,90,96])]
        if receipt.get('sequence') is not None:
            groups.append(('sequence',[0]))
        for group, anchors in groups:
            refs = receipt[group]['results']
            checked = []
            for anchor in anchors:
                file = folder/f'{anchor}.json'
                trial = read(file)
                ids = [anchor-10,anchor-5,anchor] if anchor else list(range(40,121,5))
                require(trial['model']==name and trial['device']=='cuda' and not trial['blind']
                        and trial['frame']=='ego_forward_left' and trial['anchor']==anchor
                        and trial['sampling_hz']==2 and trial['plan_dt']==.5
                        and [s['raw'] for s in trial['steps']]==ids, str(file))
                for j,step in enumerate(trial['steps']):
                    raw = step['raw']
                    packet = base/'full'/f'raw{raw:03d}.json'
                    require(step['packet']==sha(packet) and step['history']==(j<2), str(packet))
                    if j < 2:
                        continue
                    ref = refs[len(checked)]
                    require(ref['sha']==sha(file) and ref['raw']==raw and ref['model']==name,
                            'reference mismatch')
                    if raw not in cache:
                        cache[raw] = context(raw, read(packet), times, rows)
                    checked.append(check_step(step,ref,*cache[raw]))
            require(len(checked)==len(refs), 'incomplete reference')
            outputs.append(dict(model=name, group=group, rows=checked))
    total = sum(len(g['rows']) for g in outputs)
    return dict(verified=True, script_sha256=sha(Path(__file__)), source_sha256=SOURCE,
                tracks_sha256=sha(source), steps=total, dt_s=.01, ticks=301*total,
                method='scalar bicycle, rectangle separating axes and vertex-to-box distance',
                max_rounding_delta=max(r['max_abs_rounded_delta'] for g in outputs for r in g['rows']),
                first_contacts_exact=True, groups=outputs)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('gpu/pilot1'))
    parser.add_argument('--base', type=Path, default=BASE)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--models', nargs='+', choices=MODELS, default=MODELS)
    args = parser.parse_args()
    report = audit(args.root, args.models, args.base)
    if args.out:
        args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(json.dumps({k:v for k,v in report.items() if k!='groups'}))
