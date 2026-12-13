"""Check the delivered plan and signed a9 velocity controls against recorded trajectory metadata."""
import json
from speed import build, render_kwargs, HERE, TRACKS, ALIASES


def main():
    assert __debug__
    reference = json.loads((HERE / "speed.json").read_bytes())
    assert build() == reference
    for v in (-.50, .50, 0):
        plan = build(start_raw=10, end_raw=46, peak_delta_mps=v)
        assert abs(plan['rows'][28]['a9_speed_delta_mps'] - v) < 1e-5
        assert plan['summary']['swept_min_bound_m'] > 0
        for i, row in enumerate(plan['rows']):
            assert render_kwargs(plan, i)['actor'] == 'a9'
            assert render_kwargs(plan, i, 'ego_right') == render_kwargs(reference, i, 'ego_right')
            assert abs(row['a9_speed_mps'] - reference['rows'][i]['a9_speed_mps']) == 0
        assert plan['rows'][-1]['a9_speed_delta_mps'] == 0
    bad = [dict(start_raw=-1), dict(end_raw=199), dict(end_raw=10), dict(final_delta_m=8),
           dict(final_delta_m=-8), dict(peak_delta_mps=float('nan')), dict(peak_delta_mps=-1,final_delta_m=-1)]
    for params in bad:
        try:
            build(**params)
        except ValueError:
            continue
        raise AssertionError(str(params))
    print('PASS original plan, three signed profiles, 597 exposure controls and seven invalid edits')


if __name__ == '__main__':
    main()
