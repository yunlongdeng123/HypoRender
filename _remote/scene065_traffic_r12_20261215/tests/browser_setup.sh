#!/usr/bin/env bash
# All downloads, extracted files and runtime caches are confined to .tools/.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .tools
cd .tools
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
taskset -pc 14,15 $$ >/dev/null
export PATH=/root/miniconda3/bin:$PATH
python - <<'PY'
from pathlib import Path
import base64, hashlib, os, requests, tarfile, brotli

def get(name, urls, alg, digest):
    result=Path(name)
    if result.is_file():
        h=hashlib.new(alg)
        with result.open('rb') as f:
            for chunk in iter(lambda:f.read(262144),b''): h.update(chunk)
        if h.digest()==digest: return result
    for url in urls:
        try:
            print('GET',url,flush=True)
            with requests.get(url,stream=True,timeout=(15,40)) as response:
                response.raise_for_status()
                h=hashlib.new(alg)
                with result.open('wb') as f:
                    for chunk in response.iter_content(262144):
                        h.update(chunk)
                        f.write(chunk)
                if h.digest()!=digest: raise ValueError('incorrect '+alg+' '+h.hexdigest())
                print(name,result.stat().st_size,alg,h.hexdigest(),flush=True)
                return result
        except Exception as e:
            print('Retry',e,flush=True)
    raise RuntimeError('no verified source for '+name)

if not Path('chromium').is_file():
    pkg=get('chromium.tgz',
          ['https://'+host+'/@sparticuz/chromium/-/chromium-158.0.1.tgz' for host in ('registry.npmmirror.com','registry.npmjs.org')],
          'sha512',base64.b64decode('Dke+49EVhHZTFiaNV65V7+U0WCQMvQp1cDSs14zy5lSPu5hQgkv0Z13L9JOCfTKMGImHEhN9R/BlOugLE+G5Vw=='))
    with tarfile.open(pkg,'r:gz') as ar:
        print([n for n in ar.getnames() if 'bin/' in n])
        br=ar.extractfile('package/bin/chromium.br')
        dec=brotli.Decompressor()
        with open('chromium.part','wb') as out:
            process=dec.process if hasattr(dec, 'process') else dec.decompress
            for chunk in iter(lambda:br.read(131072),b''): out.write(process(chunk))
            if hasattr(dec,'finish'): dec.finish()
        if hasattr(dec,"is_finished") and not dec.is_finished(): raise ValueError('short binary')
    os.chmod('chromium.part',0o755)
    os.replace('chromium.part','chromium')
    pkg.unlink()
if not Path('fonts/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc').is_file():
    pkg=get('font.deb',
          ['https://'+host+'/ubuntu/pool/universe/f/fonts-wqy-zenhei/fonts-wqy-zenhei_0.9.45-8_all.deb' for host in ('mirrors.tuna.tsinghua.edu.cn','mirrors.aliyun.com')],
          'sha256',bytes.fromhex('496969d65dc5664a3291e678d5cbef6815dc308ee5bf37b656c00af2cb490410'))
    import subprocess
    subprocess.run(['dpkg-deb','--extract',str(pkg),'fonts'],check=True)
    pkg.unlink()
PY
mkdir -p fontcache
cat > fonts.conf <<EOF
<?xml version="1.0"?>
<!DOCTYPE fontconfig SYSTEM "urn:fontconfig:fonts.dtd">
<fontconfig>
  <dir>/usr/share/fonts/truetype/dejavu</dir>
  <dir>$PWD/fonts/usr/share/fonts/truetype/wqy</dir>
  <cachedir>$PWD/fontcache</cachedir>
</fontconfig>
EOF
export FONTCONFIG_FILE="$PWD/fonts.conf" XDG_CACHE_HOME="$PWD" HOME="$PWD"
fc-list :lang=zh | head -5
./chromium --version
sha256sum ./chromium
