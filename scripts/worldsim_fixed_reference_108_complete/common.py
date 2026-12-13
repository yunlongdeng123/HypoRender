from pathlib import Path
import os,json,subprocess,time,hashlib
WS=Path(os.environ.get('WORLDSIM_WORKSPACE_ROOT',Path.cwd())).resolve()
LOCAL=WS/'deliverables/research/S1_fixed_reference_108_complete_20261205'
REMOTE='/root/autodl-tmp/_wsjob/S1_fixed_reference_108_complete_20261205'
POOL=WS/'deliverables/research/S1_fixed_reference_baseline_20261205'
PAGE=WS/'deliverables/editable_abc_20261128/evaluation_ABC'
TARGET=[*range(100),*range(112,120)]
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');tmp.replace(p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def ssh(script):
    for trial in range(3):
        try:return subprocess.check_output(['ssh','-o','ConnectTimeout=12','-o','ServerAliveInterval=10','-o','ServerAliveCountMax=3','wm-vgpu-1011','env','CUDA_VISIBLE_DEVICES=','/root/autodl-tmp/envs/qwen-image21/bin/python','-B','-'],input=script.encode()).decode('utf-8')
        except subprocess.CalledProcessError:
            if trial==2:raise
            time.sleep(2)
