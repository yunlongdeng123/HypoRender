#!/usr/bin/env bash
# One new A query only. Releases the GPU lock before CPU admission and replay.
set -euo pipefail
cd "$(dirname "$0")"
A="$PWD"
C=/root/HypoRender/_remote
W=/root/autodl-tmp/_wsjob
D="$W/s1_surface_20261226/distill"
P=/root/autodl-tmp/envs/hyporender-cpu/bin/python
T=/root/autodl-tmp/envs/drivingeditor/bin/python
V="$C/s1_visibility_loss_20261225/teacher/viewcrafter/run.py"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export GIT_OPTIONAL_LOCKS=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
tag="${1:-A01}"
mode="${2:---student-teacher}"
[[ "$tag" =~ ^A[0-9]+$ ]]
folder="$D/$tag"
[[ -f "$folder/prepared.json" && ! -L "$folder" ]]
export TMPDIR="$folder/tmp" VC16_ENV="$folder/teacher_env"
export CUDA_CACHE_PATH="$folder/cuda" CUDA_CACHE_MAXSIZE=33554432 XDG_CACHE_HOME="$folder/cache_env"
export MPLCONFIGDIR="$folder/matplotlib" TORCH_EXTENSIONS_DIR="$folder/extensions"
mkdir -p "$TMPDIR"
exec 8>"$folder/probe.lock"
flock -n 8
case "$mode" in
  --check)
    export CUDA_VISIBLE_DEVICES=''
    "$P" -B snapshot.py "$tag" --prepare
    "$P" -B admit.py --selftest
    "$T" -B - "$V" "$folder" <<'PY'
from snapshot import *
assert os.environ['CUDA_VISIBLE_DEVICES']==''
folder=Path(sys.argv[2])
assert read(folder/'prepared.json')['integrity']['source']==sha(HERE/'snapshot.py')
assert sha(sys.argv[1])==sha(RUNNER)
import runpy
d=runpy.run_path(sys.argv[1])
assert d['D']==folder/'teacher_env' and d['SHA']==FIXED
assert Path(d['CONFIG']).is_file() and len(d['NAMES'])==16
print('runner validated, CPU import only',d['torch'].__version__)
PY
    exit 0;;
  --student-teacher|--admit) ;;
  *) exit 64;;
esac
if [[ "$mode" == --student-teacher ]]; then
  [[ ! -e "$folder/output" ]]
  [[ $(df --output=avail -B1 "$folder" | tail -n1) -gt 400000000 ]]
  exec 9<"$W/scene065_cut_20261219/fullq/.gpu_slot.lock"
  flock -n 9
  export DISTILL_SLOT=exclusive-v1
  [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]
  if [[ ! -e "$folder/student.json" ]]; then
    "$T" -Bu snapshot.py "$tag" --render 2>&1 | tee -a "$folder/student.log"
  fi
  "$P" -B - "$folder" <<'PY'
from refresh import *
folder=Path(sys.argv[1])
student=read(folder/'student.json')
q=folder/'query'
assert student['manifest_sha256']==sha(q/'manifest.json') and student['checkpoint']==A_SHA
assert student['source']==sha(HERE/'snapshot.py')
m=read(q/'manifest.json')
assert m['step']==5000 and m['raw']==77 and m['checkpoint_sha256']==A_SHA
assert m['adapter_sha256']==sha(ADAPTER) and m['source']=='frozen_student_render_only'
assert m['teacher_camera']=='CAM_FRONT' and m['edited']==[] and len(m['frames'])==16
assert not (folder/'output').exists()
for i,f in enumerate(m['frames']):
    assert i==f['index'] and f['teacher_sha256']==sha(q/'teacher'/f'{i:03}.png')
    assert all(all(x in [77,78] for x in v['trajectory_raws']) for v in f['views'].values())
    assert f['sha256']==sha(q/f['file'])
    with np.load(q/f['file']) as a:
        pixels=np.array(Image.fromarray(a['rgb'][50:]).resize((1024,576),Image.Resampling.LANCZOS))
        assert np.array_equal(pixels,np.array(Image.open(q/'teacher'/f'{i:03}.png')))
print('all inputs from current A renders')
PY
  [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]
  cd "$folder"
  "$T" -Bu "$V" --input "$folder/query/teacher" --output "$folder/output" --steps 50 --seed 123 2>&1 | tee -a "$folder/teacher.log"
  cd "$A"
  exec 9<&-
  echo 'GPU stage complete'
fi
export CUDA_VISIBLE_DEVICES=''
"$P" -B admit.py "$tag"
if [[ ! -f "$folder/refresh.json" ]]; then
  [[ -f "$folder/done.json" ]]
  exit 0
fi
"$T" -B grad.py "$tag" full
"$T" -B grad.py "$tag" resume
"$P" -B - "$folder" <<'PY'
from refresh import *
import subprocess
folder=Path(sys.argv[1])
a=read(folder/'refresh.json');b=read(folder/'replay.json')
assert not b['production'] and not b['optimizer_steps'] and not a['key']['accepted_for_training']
size=int(subprocess.check_output(['du','-sb',str(DATA)]).split()[0])
assert size<400_000_000,size
result=dict(diagnostic_pass=a['diagnostic']['diagnostic_pass'],timing=read(folder/'timing.json'),
            decision='preview_only' if a['diagnostic']['diagnostic_pass'] else 'rejected',bytes=size,student=read(folder/'student.json'),teacher_receipt=sha(folder/'output/receipt.json'),
            replay=sha(folder/'replay.json'),refresh=sha(folder/'refresh.json'),
            metrics=a['diagnostic'],admitted_for_training=False,optimizer_steps=0)
save(folder/'done.json',result)
print(a['diagnostic']['diagnostic'],a['diagnostic']['correspondence']['accept']['all']['mean'],
      'preview only, zero optimizer steps',size)
PY
