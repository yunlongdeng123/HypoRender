"""Generate the isolated U05 → U10 continuation from the immutable staged control."""
import hashlib,sys,subprocess
from pathlib import Path
E=Path(__file__).resolve().parent
R=E.parents[1]
P=R/'s1_vehicle_staged_20261229'
U=R/'s1_vehicle_b6_20261229'
J=Path('/root/autodl-tmp/_wsjob')/U.name
import early_rgb
assert __debug__ and Path(early_rgb.__file__).resolve()==E/'early_rgb.py'
early_rgb.check_pins()
PINS={
    'extend/child.py':'01375e1bf917f24563cad900da32a65c92f506456ad45975ced87aa4fb4ab015',
    'extend/driver.py':'e87a2d8a1243c061b2c6da3f69ba4e2864f43e38b2df3fd78c342d3c1af55aa3',
    'screen10.py':'041e078b4e571022a77095ab92187735c3e2dd044d19b7ce52a58c13d019a6e6',
    'post10.sh':'d489cc745e8601289490451c5a5f05d13c207b30a652684e642e16a69409c126',
    'finish.py':'9d5e473169ced48bf2feb093a6a8074de4487f211491f2ff9d43c50ec17e1554',
}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def once(s,a,b):return early_rgb.once(s,a,b)
def source(rel):
    path=P/rel
    assert sha(path)==PINS[rel],rel
    return path.read_text().replace(P.name,U.name).replace('P05','U05').replace('P10','U10').replace("'P%02d","'U%02d")
def write(rel,s):
    path=U/rel
    assert path.parent.resolve()==path.parent and not path.is_symlink()
    if path.suffix=='.py':compile(s,str(path),'exec')
    else:subprocess.run(['bash','-n'],input=s.encode(),check=True)
    if path.exists():
        if path.read_bytes()==s.encode():return
        raise FileExistsError(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('xb') as f:f.write(s.encode())
    print(rel,sha(path))
def child():
    s=source('extend/child.py')
    s=once(s,"sys.path.insert(0,str(B))","""E=B.parent/'s1_vehicle_timing_20261229'/'early'
sys.path[:0]=[str(E),str(B)]
import early_rgb
assert Path(early_rgb.__file__).resolve()==E/'early_rgb.py'""")
    s=once(s,"upstream=pin,staged=sha", "upstream=pin,early_sha=sha(E/'early_rgb.py'),lineage_sha=sha(E/'lineage.py'),prune_proxy_sha=sha(E/'prune_proxy.py'),design=sha(E.parent/'design.json'),grid_audit=sha(B/'grid_audit.py'),staged=sha")
    s=once(s,"    ns=dict(__name__='position_extension'",'''    src=early_rgb.adapt_extension(src,'B6')
    # Install once in the common path so --check exercises identical bindings.
    edit("    early_rgb.install(tr,'B6',extension=True)\\n","")
    edit('    tr.dual=dual',"""    tr.dual=dual
    import lineage
    assert Path(lineage.__file__).resolve()==E/'lineage.py'
    grid=early_rgb.install(tr,'B6',extension=True)
    lineage.install(tr,'B6',out)
    assert tr._timing_rgb is grid is tr.dual
    assert grid.first==500 and grid.arm=='B6' and grid.base is dual
    assert tr.native.densify._staged and tr.native.densify._uid_ledger""")
    edit("    rec=dict(status='CPU_PASS',sources=pins", """    rec=dict(status='CPU_PASS',arm='B6',first_960=500,rgb=[960,640],geometry=[480,320],lineage=True,sources=pins""")
    edit("            stats=row['stats']", """            stats=row['stats']
            assert stats['grid_arm']=='B6' and stats['rgb_phase']=='SH' and stats['rgb_first_960']==500
            assert (stats['geometry_width'],stats['geometry_height'])==(480,320)""")
    ns=dict(__name__='position_extension',E=E,early_rgb=early_rgb''')
    s=s.replace("without re-running U05's 3NN.","without re-running any initialization hooks.")
    return s
def driver():
    s=early_rgb.adapt_driver(source('extend/driver.py'),'B6')
    s=once(s,"Z=OLD/'scale_z'","""E=B.parent/'s1_vehicle_timing_20261229'/'early'
HI=B.parent/'s1_d_hires_20261227'
sys.path[:0]=[str(E),str(B)]
Z=OLD/'scale_z'""")
    s=once(s,"    assert all(sha(p)==h for p,h in PINS.items())","""    assert cpu['arm']=='B6' and cpu['first_960']==500 and cpu['lineage']
    assert cpu['rgb']==[960,640] and cpu['geometry']==[480,320]
    touched=dict(early_sha=E/'early_rgb.py',lineage_sha=E/'lineage.py',prune_proxy_sha=E/'prune_proxy.py',
                 design=E.parent/'design.json',grid_audit=B/'grid_audit.py')
    hi_receipt=HI/'records/rgb_check.json'
    manifest=Path(read(hi_receipt)['cache'])/'manifest.json'
    for k,p in touched.items():assert cpu['sources'][k]==sha(p),p
    assert cpu['sources']['rgb']==sha(hi_receipt) and cpu['sources']['manifest']==sha(manifest)
    for p in [*touched.values(),HI/'dual.py',HI/'native_rgb.py',hi_receipt,manifest]:
        assert extra[str(p)]==sha(p),p
    local.extend([*touched.values(),HI/'dual.py',HI/'native_rgb.py',hi_receipt])
    assert all(sha(p)==h for p,h in PINS.items())""")
    s=once(s,"marker['arm']=='B2'", "marker['arm']=='B6'")
    s=once(s,"        assert marker['scale_code']", """        assert marker['early_sha']==sha(E/'early_rgb.py') and marker['lineage_sha']==sha(E/'lineage.py')
        assert marker['prune_proxy_sha']==sha(E/'prune_proxy.py') and marker['first_960']==500
        assert marker['scale_code']""")
    s=once(s,"    return events\n\ndef free", """    from grid_audit import verify_leg
    verify_leg(r)
    return events

def free""")
    s=once(s,"    if (r/'topology.jsonl').is_file():aux.append(r/'topology.jsonl')","""    if (r/'topology.jsonl').is_file():aux.append(r/'topology.jsonl')
    aux.append(r/'hires.json')
    aux.extend(sorted((r/'lineage').glob('B6_*.npz')))""")
    s=once(s,"    # The 3NN intervention belongs to step zero only. Bind its receipt to the","    # Reuse the untouched initial scales and bind the original U05 source to the")
    s=once(s,"    # formal R -> SH transition rather than using it to initialize any resumes.","    # formal R to SH transition. The RGB and observation hooks remain active.")
    return s
def main():
    assert U.resolve()==U and not (J/'scale_z/engineering').exists()
    write('extend/child.py',child())
    write('extend/driver.py',driver())
    s=source('screen10.py')
    s=once(s,"prior=B.parent/'s1_vehicle_b6_20261229/tail_actor_L10.json'",
             "prior=B.parent/'s1_vehicle_knn_20261229/tail_actor_L10.json'\n    assert sha(prior)=='50d23c4b1f40bc2d63ed3c9ff6c912bdabedf298139995a1cf785c8622c7c0e4'")
    write('screen10.py',s)
    write('post10.sh',source('post10.sh'))
    s=source('finish.py')
    s=once(s,"    runs={}","""    assert ours==history(J.parent/'s1_vehicle_staged_20261229','P05')
    runs={}""")
    s=once(s,"    result=dict(source=", "    result=dict(arm='B6',rgb=[960,640],first_960=500,geometry=[480,320],B2_matched_draws=len(ours),source=")
    write('finish.py',s)
if __name__=='__main__':main()

