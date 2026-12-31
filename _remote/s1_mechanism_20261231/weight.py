"""Audit local post-fit probes on the frozen common-14 target LPIPS scale."""
import argparse
import hashlib
import json
import math
import statistics as st
from pathlib import Path

METHODS = ("clone0", "clone16", "split0", "split16", "dc16", "contrast16", "omni")
PSNR_ORDER = ("g", "clone0", "clone16", "split0", "split16")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def view_rows(sp, co):
    check(sp['order'] == ['G10','clone_unfit','clone_fit','split_unfit','split_fit','Omni40_lpips_only']
          and co['lpips_order'] == ['G10','parent','split','Omni40'], "Unexpected LPIPS order")
    left = [r for r in co['observations'] if r['group'] == 'left_only']
    key = lambda r: (r['actor'], r['raw'])
    colors = {key(r): r['lp'] for r in left}
    obs = sp['observations']
    check(len(set(map(key, obs))) == len(obs) == len(colors) == len(left) == 75
          and set(map(key, obs)) == set(colors), "Mismatched or repeated actor/time")
    for r in obs:
        g, c, cf, s, sf, o = r['lp']
        cg, dc, ct, oo = colors[key(r)]
        check(abs(g-cg) < 1e-7 and abs(o-oo) < 1e-7, "Reference mismatch")
        check(len(r['psnr']) == len(PSNR_ORDER), "Unexpected PSNR order")
        yield dict(actor=r['actor'], raw=r['raw'], psnr=dict(zip(PSNR_ORDER,r['psnr'])),
                   g=g, clone0=c, clone16=cf,
                   split0=s, split16=sf, dc16=dc, contrast16=ct, omni=o,
                   clone_gain=c-cf, split_gain=s-sf, extra_gain=(s-sf)-(c-cf),
                   initial_penalty=s-c, final_penalty=sf-cf,
                   clone0_damage=c-g, split0_damage=s-g)


def summarize(rows):
    avg = lambda k: st.mean(r[k] for r in rows)
    keys = ['g', *METHODS, 'clone_gain', 'split_gain', 'extra_gain',
            'initial_penalty', 'final_penalty', 'clone0_damage', 'split0_damage']
    m = {k: avg(k) for k in keys}
    check(abs(m['initial_penalty'] - m['extra_gain'] - m['final_penalty']) < 1e-12,
          "Endpoint identity failed")
    def corr(x, y):
        a, b = zip(*((r[x], r[y]) for r in rows))
        return round(st.correlation(a, b), 12) if len(set(a)) > 1 and len(set(b)) > 1 else None
    def psnr_vs(arm, ref='g'):
        gains = [r['psnr'][arm]-r['psnr'][ref] for r in rows]
        return dict(gain_db=st.mean(gains), improved=sum(x>0 for x in gains),
                    decreased=sum(x<0 for x in gains),
                    lpips_better_but_psnr_lower=sum(v<0 and r[arm]<r[ref] for v,r in zip(gains,rows)))
    return dict(n=len(rows), mean=m,
                psnr_db={k:st.mean(r['psnr'][k] for r in rows) for k in PSNR_ORDER},
                psnr_vs_g={k:psnr_vs(k) for k in PSNR_ORDER[1:]},
                psnr_split16_vs_clone16=psnr_vs('split16','clone16'),
                recovered_relative=m['extra_gain']/m['initial_penalty'] if m['initial_penalty']>0 else None,
                r_initial_extra=corr('initial_penalty','extra_gain'),
                r_initial_final=corr('initial_penalty','final_penalty'),
                split0_worse_g=sum(r['split0_damage']>0 for r in rows),
                clone0_better_g=sum(r['clone0_damage']<0 for r in rows),
                split0_worse_clone=sum(r['initial_penalty']>0 for r in rows),
                extra_positive=sum(r['extra_gain']>0 for r in rows),
                extra_positive_split16_wins=sum(r['extra_gain']>0 and r['final_penalty']<0 for r in rows),
                split16_wins=sum(r['final_penalty']<0 for r in rows),
                split16_better_g=sum(r['split16']<r['g'] for r in rows),
                clone16_better_g=sum(r['clone16']<r['g'] for r in rows))


def audit(base):
    ev = json.loads((base/'evidence.json').read_bytes())
    hashes = {}
    def verified(name):
        b = (base/name).read_bytes()
        h = hashlib.sha256(b).hexdigest()
        check(ev['files'][name] == h, f"Source changed: {name}")
        hashes[name] = h
        return json.loads(b)
    score, sp, co = map(verified, ('summary.json','spatial_eval.json','color_eval.json'))
    for params in [sp['parameters'], co['parameter']]:
        check(params['checkpoint'] == ev['checkpoint'] and params['steps'] == 16, "Method mismatch")
    rows = list(view_rows(sp, co))
    sel = sorted({r['actor'] for r in rows}, key=lambda a:int(a[1:]))
    m, o = [score['models'][k]['common14'] for k in ['G10','Omni40']]
    counts = {a:v['n'] for a,v in m['by_actor'].items()}
    check(len(counts) == 14 and sum(counts.values()) == 2079
          and counts == {a:v['n'] for a,v in o['by_actor'].items()}, "Actor denominators")
    def equal(z):
        value = st.mean(v['target_lpips'] for v in z['by_actor'].values())
        check(abs(value-z['actors_equal']['target_lpips'])<1e-12, "Bad aggregate")
        return value
    g, omni = equal(m), equal(o)
    gap = g-omni
    def gains(rr):
        return {k:math.fsum((r['g']-r[k]) / (len(counts)*counts[r['actor']]) for r in rr)
                for k in METHODS}
    def effect(rr):
        diff = gains(rr)
        return dict(lpips_drop=diff, gap_closed_pct={k:100*v/gap for k,v in diff.items()})
    weighted = effect(rows)
    closure = verified('cohort_summary.json')['all_score_share']['G10']['actor_equal_fraction']
    check(abs(weighted['gap_closed_pct']['omni']/100-closure)<1e-8, 'Mismatched Omni projection')
    weighted['projected_lpips'] = {k:g-v for k,v in weighted['lpips_drop'].items()}
    drop = weighted['lpips_drop']
    weighted['extra_recovered_relative'] = 1 - (drop['clone16']-drop['split16'])/(drop['clone0']-drop['split0'])
    by_actor = {}
    def sensitivity(rr):
        s = summarize(rr)
        return dict(n=len(rr), extra_positive=s['extra_positive'], split16_wins=s['split16_wins'],
                    **{k:s['mean'][k] for k in ['initial_penalty','extra_gain','final_penalty']},
                    split16_gain_vs_g=s['mean']['g']-s['mean']['split16'],
                    remaining_gap_closed_pct=effect(rr)['gap_closed_pct'])
    without_actor = {}
    for a in sel:
        rr = [r for r in rows if r['actor']==a]
        ae = effect(rr)
        by_actor[a] = dict(**summarize(rr), **ae, full_n=counts[a],
                           share_of_hard_net_pct=100*ae['lpips_drop']['omni']/weighted['lpips_drop']['omni'])
        without_actor[a] = sensitivity([r for r in rows if r['actor']!=a])
    blocks = {}
    for size in (5, 10, 20):
        blocks[size] = {i*size:sensitivity([r for r in rows if r['raw']//size != i])
                        for i in sorted({r['raw']//size for r in rows})}
    return dict(sha256=hashes, checkpoint=ev['checkpoint'],
                definitions=[
                    "Views are aligned by actor and raw time in CAM_FRONT_LEFT, one paired row per key.",
                    "Unweighted means are across observations. Penalty = split - clone. Gain = before - after.",
                    "PSNR is the vehicle RGB dB per observation. PSNR gain is the dB difference arm minus reference.",
                    "Extra gain = initial penalty - final penalty. Correlations share terms and do not measure causation.",
                    "Only these rows change. LPIPS drop = sum((G10 - method) / (14 * full actor count)).",
                    "Omni projection substitutes the Omni score only for those rows. contrast16 is the local color basis.",
                    "Omissions leave original denominators fixed and restore omitted rows to G10. Remaining means exclude them.",
                    "Raw-time blocks start at zero and remove all actors together. No refitting or independent sample inference."],
                common14=dict(g=g, omni=omni, gap=gap, counts=counts, **weighted),
                hard=summarize(rows), by_actor=by_actor, omit_actor=without_actor,
                omit_raw_blocks=blocks)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=Path('outputs/geometry'))
    p.add_argument('--output', type=Path, default=Path(__file__).with_suffix('.json'))
    args = p.parse_args()
    result = audit(args.input)
    args.output.write_bytes((json.dumps(result, indent=2, allow_nan=False)+'\n').encode())
