"""CPU-only synthetic optimizer, real source XYZ, frozen capture mask and frozen target scales."""
import os
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
assert all(os.environ[x]=='1' for x in ('OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OPENBLAS_NUM_THREADS'))
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
from initlib import *
import ast, tempfile, types, inspect, dis
import numpy as np
from scipy.spatial import cKDTree
import train_stage as worker
import sigma_only as intervention
import driver

def parse_only(root,tr):
    tree=ast.parse((R/'code/train.py').read_text())
    fun,=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='main']
    i,=[i for i,node in enumerate(fun.body) if ast.unparse(node).startswith('cli = ap.parse_args()')]
    fun.body=fun.body[:i+1]+ast.parse('return cli').body
    scope=vars(tr).copy()
    exec(compile(ast.fix_missing_locations(ast.Module([fun],[])),'parser_only','exec'),scope)
    original=sys.argv
    try:
        for tag,(method,phase,until,anchor,shared) in OPS.items():
            sys.argv=argv(root,tag,0.5 if tag=='test_SH' else 0.)
            cli=scope['main']()
            assert (cli.method,cli.phase,cli.until,cli.shared)==(method,phase,until,shared)
            assert cli.output==str(root/tag) and cli.resume==(str(root/anchor) if anchor else None)
            assert cli.shadow_objective==('domain' if shared else 'legacy')
            assert not cli.evaluate_only and cli.shadow_geometry=='R' and cli.checkpoint_only
    finally:sys.argv=original
    code={}
    exec(worker.compiled_export(),code)
    globals_used={inst.argval for inst in dis.get_instructions(code['export']) if inst.opname=='LOAD_GLOBAL'}
    assert not globals_used-{'setup','sys','SimpleNamespace','np','Image','CAMS','read','save','sha','math','str','float','len','list','range','bool','sum','print','dict','AssertionError'},globals_used
    src=inspect.getsource(tr.setup)
    assert src.index('native.create(')<src.index('apply_capture_mask(')<src.index('FullRenderer(')
    assert 'if not cli.resume' in src
    assert 'return self._xyz' in inspect.getsource(tr.RoadStatic.get_xyz.fget)
    assert 'self.bank.scale' in inspect.getsource(tr.RoadStatic.create_from_pcd)
    assert 'distCUDA2' in (R/'engine/scene/gaussian_model.py').read_text()

def simulation(root,out,tr,pins):
    torch=tr.torch
    assert not torch.cuda.is_initialized() and torch.get_num_threads()==1
    cfg=read(R/'config_C.json')
    ids,points,sel=intervention.seed_table()
    plan=intervention.load_plan(PLAN,pins['plan'])
    contract=read(A.parent/'plan.json')
    units=float(np.linalg.norm(np.loadtxt(R/'inputs/transform_matrix.txt')[:3,0]))
    with np.load(cfg['capture_box_mask'],allow_pickle=False) as z:
        xyz=z['xyz_model']
    assert len(xyz)==458898
    assert np.array_equal(xyz[plan['uid']],plan['before'])
    d=cKDTree(xyz).query(plan['before'],k=4,workers=1)[0]
    assert (d[:,0]==0).all()
    meter=np.sqrt(np.maximum(np.square(d[:,1:]).mean(1),1e-7))/units
    assert np.allclose(np.percentile(meter,contract['percentiles']),contract['old_sigma_m'],rtol=0,atol=6e-7)
    assert np.allclose(np.percentile(plan['sigma_m'],contract['percentiles']),contract['new_sigma_m'],rtol=0,atol=6e-7)
    ix=intervention.decode(plan,ids,points)
    errors=[]
    def fail(key,fn):
        try:fn()
        except (AssertionError,RuntimeError,FileNotFoundError):errors.append(key)
        else:raise AssertionError('Guard not triggered: '+key)
    def bad(key,k,v):
        altered=plan.copy()
        altered[k]=v
        fail(key,lambda:intervention.decode(altered,ids,points))
    bad('height','after',plan['after']+np.float32(.001))
    bad('duplicate_id','uid',np.roll(plan['uid'],1).clip(min=plan['uid'][1]))
    bad('unknown_id','uid',plan['uid']+1000000)
    bad('zero_scale','sigma_m',plan['sigma_m']*0)
    bad('scale_dtype','sigma_m',plan['sigma_m'].astype('d'))
    bad('missing_shape','before',plan['before'][:1])
    bad('old_field','delta',plan['after'])
    old=points[ix[0],0].copy()
    points[ix[0],0]+=np.float32(.001)
    fail('stale_xyz',lambda:intervention.decode(plan,ids,points))
    points[ix[0],0]=old
    fail('checksum',lambda:intervention.load_plan(PLAN,'0'*64))
    fail('missing_smoke_gate',lambda:gate(root))
    fail('invalid_attempt',lambda:job('../test'))
    fail('implicit_gpu_entry',lambda:driver.execute('r0','all'))
    class Dummy:
        surgery=None
        get_xyz=tr.RoadStatic.get_xyz
        bank=types.SimpleNamespace(scale=units)
        def __init__(self):
            n=len(xyz)
            self.research_uid=torch.arange(n)
            self._sgcm_lineage_ids=self.research_uid.clone()
            fake=np.zeros((n,3),dtype=np.float32)
            fake[plan['uid']]=np.log(meter[:,None]*units)
            self.optimizer=types.SimpleNamespace(state={},param_groups=[])
            for k in read(BASE/'formal_R/capture_box_initialization.json')['retained_parameter_sha256']:
                array=xyz if k=='xyz' else fake if k=='scaling' else np.zeros((n,1),dtype='f')
                param=torch.nn.Parameter(torch.from_numpy(array))
                setattr(self,'_'+k,param)
                self.optimizer.param_groups.append(dict(name=k,params=[param]))
        def prune_points(self,reject):
            keep=~reject
            for g in self.optimizer.param_groups:
                param=torch.nn.Parameter(g['params'][0][keep])
                setattr(self,'_'+g['name'],param)
                g['params'][0]=param
            self.research_uid=self.research_uid[keep]
            self._sgcm_lineage_ids=self._sgcm_lineage_ids[keep]
    model=Dummy()
    original=tr.apply_capture_mask
    params=[model,cfg['capture_box_mask'],cfg['capture_box_receipt']]
    forbid=types.SimpleNamespace(apply_capture_mask=original)
    worker.init_hook(forbid,out,PLAN,pins['plan'],False)
    fail('resume_reapply',lambda:forbid.apply_capture_mask(*params))
    hit=worker.init_hook(tr,out,PLAN,pins['plan'],True)
    selection=tr.apply_capture_mask(*params)
    assert selection['rows_after']==len(points) and np.array_equal(model.get_xyz.detach().numpy(),points)
    assert selection['roads_retained']==15927
    fail('double_apply',lambda:tr.apply_capture_mask(*params))
    fail('already_started',lambda:intervention.apply(model,dict(selection,optimizer_updates=1),plan,pins['plan']))
    report,=hit
    assert report==read(out/'init_applied.json')
    assert report['changed_groups']==['scaling'] and report['changed']==232
    assert np.max(abs(meter-report['before_m']))<2.e-7
    assert report['probe']['uid']==394304 and abs(report['probe']['before_m']-contract['target_probe'][1])<1.e-7
    assert abs(report['probe']['after_m']-contract['target_probe'][2])<1.e-7
    assert not torch.cuda.is_initialized()
    return dict(negative_tests=errors,actual_mask_filter=True,rows_before=len(xyz),rows_after=len(points),
        ordinary_before=sel['ordinary_before'],supplementary_protected=selection['roads_retained'],
        model='Real seed positions. Pre-filter full-cloud RMS from cKDTree on CPU. Unselected scales and non-position groups simulated.',
        probe=report['probe'],changed=report['changed'],before_m=report['before_m_pct'],after_m=report['after_m_pct'],
        rng_equal=report['rng_equal'],lineage_equal=report['lineage_equal'],unchanged_xyz=True,
        nonselected_scales_equal=report['unselected_scales_bitwise_equal'],changed_groups=report['changed_groups'])

def restore_test(root,tr):
    torch=tr.torch
    x={'step':2000,'method':'R','origin':{},'shadow_contract':{'variant':'legacy','evidence_sha256':'xxx'},
       'receiver_cache':{},'road_cache':{},'tensor':torch.arange(6),'array':np.arange(3),'tuple':(1,2)}
    p1,p2=root/'before.pt',root/'after.pt'
    torch.save(x,p1)
    torch.save(x,p2)
    exact=worker.check_restore(p1,p2,True)
    y=dict(x,method='SH',origin={'source':str(p1),'shared_updates':2000},
           shadow_contract={'variant':'domain','evidence_sha256':'xxx'})
    torch.save(y,p2)
    formal=worker.check_restore(p1,p2,False)
    y['receiver_cache']={'indices':torch.arange(2)}
    torch.save(y,p2)
    early=worker.check_restore(p1,p2,False,True)
    y['tensor']=torch.arange(6)+1
    torch.save(y,p2)
    try:worker.check_restore(p1,p2,False,True)
    except AssertionError as e:assert str(e)=='restore.tensor'
    else:raise AssertionError('corrupt state accepted')
    return dict(mock=True,exact=exact['exact'],formal_exclusions=formal['exclusions'],
                early_shadow_exclusions=early['exclusions'],perturbation_blocked=True)

def archived_log_test():
    t=[]
    for tag in ('formal_R','formal_SH'):
        path=BASE/tag
        seq=rows(path/'steps.jsonl')
        driver.audit_steps(tag,seq,read(path/'finished.json'),read(path/'effective_protocol.json'))
        t.extend(seq)
    meta=driver.compare(BASE,t)
    assert not meta['full']['draw_differences'] and not meta['sgcm']['different']
    assert len(t)==5000 and meta['full']['loss_delta_abs_max']==0
    t[0]=dict(t[0],time_shift=.25,static_points=t[0]['static_points']+1)
    altered=driver.compare(BASE,t)
    assert altered['full']['draw_differences']==altered['full']['topology_count_differences']==1
    assert altered['full']['first_draw_difference']==altered['full']['first_topology_count_difference']==1
    return dict(archived_steps=len(t),draws=meta['D_draws'],sgcm_events=meta['sgcm']['total'],perturbed_example_detected=True)

def main():
    pins=freeze()
    assert os.getenv('S1_INIT_ACTION') is None and __debug__
    assert os.getenv('CUDA_VISIBLE_DEVICES')==''
    with tempfile.TemporaryDirectory(prefix='cpu_',dir=G) as tmp:
        root=Path(tmp)
        out=root/'test_R'
        out.mkdir()
        tr=worker.install(root,out)
        parse_only(root,tr)
        proof=simulation(root,out,tr,pins)
        proof['mock_restore']=restore_test(root,tr)
        log=archived_log_test()
        assert not tr.torch.cuda.is_initialized()
    assert freeze()==pins
    record=dict(status='CPU_PLAN_VERIFIED',pins=pins,simulation=proof,parser=list(OPS),
        archived_log_test=log,python=sys.version.split()[0],torch=tr.torch.__version__,cpu_threads=tr.torch.get_num_threads(),
        training_updates=0,gpu_initialized=False,prior='./../plan.json',
        pending=['Actual native CUDA step-zero sigma values','600+ CUDA seconds, full-state replay and cold evaluation',
            'Independent formal training from seed 0 to 2K then 5K, original 480x320 tricam holdout',
            'Separate matched geometry, editing and consistency checks'])
    if not (G/'ready.json').is_file() or read(G/'ready.json')!=record:
        save(G/'ready.json',record)
    save(A/'cpu.json',record)
    print(record['status'],record['simulation'],sha(G/'ready.json'),flush=True)

if __name__=='__main__':main()
