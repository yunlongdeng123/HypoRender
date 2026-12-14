"""Build the corrected CPU depth sorter alongside the selected release. Do not alter StreetWorld."""
from pathlib import Path
from hashlib import sha256
import subprocess, argparse
ROOT=Path(__file__).resolve().parents[1]
SRC=Path('/root/autodl-tmp/_wsjob/streetworld_iteration_20261212/visual')
def content(p,h):
    data=p.read_bytes()
    if sha256(data).hexdigest()!=h: raise ValueError(str(p))
    return data
def build(out):
    a=content(SRC/'splat.cpp','2ad5d80336dface09feed7180db58b0a1e815a930fa598490af7ddc57d32f7dd').decode()
    content(SRC/'observation.cpp','63cb87e42cdc52790c0d0051285a71dbe1d0fa13914687e7843061a56d9b5707')
    # Positive IEEE float keys can differ in bit 30 (2 m boundary).
    # The original three 10-bit passes dropped it. Keep the stable order for equal depths.
    for f,g in [('bins[3][1024]','bins[3][2048]'),('i&1023','i&2047'),('i>>10&1023','i>>11&2047'),
                ('i>>20&1023','i>>22&2047'),('i>>(10*j))&1023','i>>(11*j))&2047')]:
        if a.count(f)!=1:raise ValueError(f)
        a=a.replace(f,g)
    out.mkdir(parents=True,exist_ok=True)
    src=out/'splat_metric.cpp'
    library=out/'libsplat_metric.so'
    if not src.exists():src.write_bytes(a.encode())
    content(src,'b323b4319afb14454e115b0d688a2e5f1ad60552a4c1c702c4f13a0a08d4b796')
    if not library.exists():
        subprocess.run(['g++','-std=c++17','-O3','-march=native','-ffast-math','-fopenmp','-fPIC',
                        '-shared',src.name,str(SRC/'observation.cpp'),'-o',library.name],cwd=out,check=True)
    print(sha256(library.read_bytes()).hexdigest(),library)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=ROOT)
    build(p.parse_args().out.resolve())
