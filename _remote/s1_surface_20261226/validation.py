def validate(rows,arm):
    chosen=[v for v in rows if 'surface_arm' in v['stats']]
    assert len(chosen)==sum(x['camera_name']=='CAM_FRONT_RIGHT' for x in rows)
    expected=['C','D','E'] if arm=='smoke' else [arm]
    out={'arms':expected}
    for x in chosen:
        assert x['camera_name']=='CAM_FRONT_RIGHT' and x['stats']['surface_arm']==(('C','D','E')[x['step']%3] if arm=='smoke' else arm)
    for k in expected:
        ss=[x['stats'] for x in chosen if x['stats']['surface_arm']==k and x['stats'].get('median_target',0)>0]
        assert len(ss)>=35
        def series(key):return [float(s[key]) for s in ss if key in s]
        def count(key):
            v=series(key);assert all(map(math.isfinite,v))
            return sum(q>0 for q in v)
        assert count('median_depth')>20
        if k=='C':
            assert count('opacity_excluded_l2')>20 and count('opacity_retained_l2')>20 and not series('surface_loss')
        else:
            assert count('surface_loss')>20 and not series('opacity_excluded_l2')
            assert count('surface_opacity_grad_l2')>0
            if k=='E':assert count('surface_free_loss')>0 and count('surface_free_opacity_grad_l2')>0
            else:assert not count('surface_free_loss')
        out[k]=dict(active=len(ss),metrics={key:dict(n=len(series(key)),positive=count(key),mean=sum(series(key))/len(series(key)),maximum=max(series(key))) for key in sorted(set.union(*(set(s) for s in ss))) if key!='surface_arm' and (key.startswith('surface_') or key.startswith('opacity_') or key=='median_depth')})
    return out

