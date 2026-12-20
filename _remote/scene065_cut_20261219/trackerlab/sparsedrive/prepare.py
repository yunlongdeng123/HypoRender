"""Remote only. Use the existing Python 3.9 cu118 runtime, do not mutate it."""
from pathlib import Path
import hashlib, json, os, subprocess, sys
V=Path(__file__).resolve().parent
os.chdir(V)
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for data in iter(lambda:f.read(1<<20),b''): h.update(data)
    return h.hexdigest()
def call(*cmd):
    return subprocess.run([str(x) for x in cmd],check=True)
def get(name, url, expected=None):
    p=Path(name)
    if not p.exists():
        tmp=p.with_suffix(p.suffix+'.partial')
        call('curl','-fsSL','--retry','4','--retry-all-errors','--connect-timeout','10','--max-time','420','-o',tmp,url)
        if expected: assert sha(tmp)==expected, name
        os.replace(tmp,p)
    digest=sha(p)
    if expected: assert digest==expected, name
    print(name,digest,flush=True)
def prepare():
    get('src.tar.gz','https://codeload.github.com/swc-17/SparseDrive/tar.gz/ec0225d4b7a2dd7e6ce10179a2b7660dcb74b2f1',
        '388a579ccfd4b227a49cd4a88cb169aecad9b3e4e707db1fac88fb0c85864050')
    if not Path('src').exists():
        Path('src').mkdir()
        call('tar','xzf','src.tar.gz','--strip-components=1','-C','src')
    get('stage2.pth','https://github.com/swc-17/SparseDrive/releases/download/v1.0/sparsedrive_stage2.pth',
        'a9786bd3398907666ef436b287b465d6de8c424467413648e4614e0b884db7ad')
    get('parser_vendor.py','https://raw.githubusercontent.com/lllcccfff/policy-launcher/fcf47b3922b55de9f5b1c9a1d01e3bcfa0f92d95/sparsedrive/dataparser.py',
        'fb027e9afa2f0c6f5925cf58c42df4df60a908002523da8dee5fc788ca3e871d')
def gpu_deps():
    wheel='flash_attn-2.5.8+cu118torch2.1cxx11abiFALSE-cp39-cp39-linux_x86_64.whl'
    get(wheel,'https://github.com/Dao-AILab/flash-attention/releases/download/v2.5.8/'+wheel.replace('+','%2B'),'813c25d379baf16c0c559b38d7fab3561ad62e845ae07bf8d91b157bd54d3ef5')
    if not Path('overlay/flash_attn').exists():
        call(sys.executable,'-m','pip','install','--no-index','--no-deps','--target','overlay',wheel)
    base='https://developer.download.nvidia.cn/compute/cuda/redist/'
    get('redistrib.json',base+'redistrib_11.8.0.json','941a950a4ab3b95311c50df7b3c8bca973e0cdda76fc2f4b456d2d5e4dac0281')
    manifest=json.loads(Path('redistrib.json').read_bytes())
    dest=Path('cuda')
    dest.mkdir(exist_ok=True)
    for key in ('cuda_nvcc','cuda_cudart','cuda_cccl','libcublas','libcusolver','libcusparse'):
        item=manifest[key]['linux-x86_64']
        name=key+'.tar.xz'
        get(name,base+item['relative_path'],item['sha256'])
        import lzma, shutil
        cmd=['tar','xf','-','--strip-components=1','-C',str(dest)]
        if key.startswith('lib'): cmd += ['--wildcards','*/include/*']
        with lzma.open(name) as data, subprocess.Popen(cmd,stdin=subprocess.PIPE) as tar:
            shutil.copyfileobj(data,tar.stdin,length=1024*1024)
            tar.stdin.close()
            assert tar.wait()==0
    if not (dest/'lib64').exists(): (dest/'lib64').symlink_to('lib',target_is_directory=True)
if __name__=='__main__':
    prepare()
    if '--gpu-deps' in sys.argv: gpu_deps()
