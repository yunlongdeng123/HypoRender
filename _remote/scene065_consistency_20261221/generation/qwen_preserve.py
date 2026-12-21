"""Pre-registered prompt-only retest. The first recipe and all its receipts remain unchanged."""
import os,sys,argparse
import qwen_full as wf
original=wf.OUT
wf.OUT=wf.D/'qwen_preserve'
wf.PROMPT=(
    'Use minimal, conservative photographic restoration over this whole image. Remove only obvious '
    'reconstruction speckles and doubled edges. Preserve the input exposure, white balance, hues, '
    'contrast and local brightness exactly. Keep the original camera, framing, geometry, occlusions, '
    'road markings, sky, shadows, every vehicle and person unchanged. Preserve their position, shape, '
    'paint color, glass, lights and visibility. Keep all unreadable license plates, logos, signs and '
    'uncertain textures blurred as in the input. Never invent characters, emblems, reflections or '
    'details. Leave cropped objects cropped. Return an opaque photograph.')
# All imports below bind the isolated recipe, also in spawned worker interpreters.
import qwen_full_index as idx
import qwen_full_pilot as p
import qwen_formal as f
import qwen_resident as r
import qwen_layout as layout
import qwen_formal_engine as eng
from qwen_full import OUT,D,MODEL,read,sha,require,save

def pins():
    return {k:sha(OUT/k/'inputs.json') for k in ('four','clip')}
def version():
    return dict(prompt=wf.PROMPT,script=sha(__file__),primary_prompt=read(original/'four/inputs.json')['prompt'],
        original_index=sha(original/'inputs_597.json'),candidate_index=sha(OUT/'inputs_597.json'),
        pilots=pins(),predecessor=sha(D.parent/'review/clip/findings.json'),design='prompt only',
        primary_retest=['unreadable plate detail retained as blur','vehicle identity, pose, occlusion, lights',
                        'side brightness excursions at raw049','temporal RGB difference relative to real',
                        'co-visible RGB difference and position on the same samples'],
        scope='four moments before consecutive 13, both stages require independent review')
def validate():
    base=read(original/'inputs_597.json')
    trial=read(OUT/'inputs_597.json')
    require(base['rows']==trial['rows'] and len(trial['rows'])==597,'full index')
    require(base['recipe']|{'prompt':wf.PROMPT}==trial['recipe'] and wf.PROMPT!=base['recipe']['prompt'],'recipe confound')
    require(wf.PROMPT==eng.PROMPT==p.PROMPT==idx.PROMPT,'prompt binding')
    require(OUT==p.OUT==r.OUT==f.OUT==layout.OUT==idx.OUT and OUT!=original,'isolation')
    for k in ('four','clip'):
        prior=read(original/k/'inputs.json')
        new=p.plan(k)
        require(len(prior['rows'])==len(new['rows']),'length')
        require(all(a|{'token_sha256':b['token_sha256']}==b and a['token_sha256']!=b['token_sha256']
                    for a,b in zip(prior['rows'],new['rows'],strict=True)),'non-text input drift')
        require(all(new[i]==prior[i] for i in new if i not in ('rows','prompt')),'setting drift')
    return version()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['prepare','check','four','clip','all'])
    parser.add_argument('--run-gpu-for-input-sha256')
    opts=parser.parse_args()
    if opts.stage=='prepare':
        os.environ['CUDA_VISIBLE_DEVICES']=''
        idx.main()
        wf.prepare()
        save(OUT/'policy.json',validate())
    policy=read(OUT/'policy.json')
    require(policy==validate(),'recipe changed')
    r.PINS=pins()
    f.PIN=policy['candidate_index']
    opts.model_dir=MODEL
    print('PRESERVE',sha(OUT/'policy.json'),policy['pilots'],f.PIN,flush=True)
    if opts.stage in ('check','prepare'):return
    if opts.stage=='four':
        import fcntl
        with (D/'gpu.lock').open('a') as slot:
            fcntl.flock(slot,fcntl.LOCK_EX|fcntl.LOCK_NB)
            p.pilot('four',opts.run_gpu_for_input_sha256)
    elif opts.stage=='clip':
        r.run(opts)
    else:
        layout.run(opts)
if __name__=='__main__':main()
