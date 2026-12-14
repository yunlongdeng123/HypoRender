"""CPU hash verification of the existing frozen Qwen weights and original C code."""
from pathlib import Path
import time
import pipeline as p

def main():
    begun=time.monotonic();receipt=Path('/root/autodl-tmp/models/Qwen/Qwen-Image-2.1/download_receipt_20261201.json')
    rec=p.read(receipt);rows=[]
    for f in rec['files']:
        path=Path(f['path']);expected=f.get('verified_sha256') or f.get('sha256')
        assert expected and path.is_file() and path.stat().st_size==f['bytes'],f['file']
        actual=p.sha(path);assert actual==expected,(f['file'],actual,expected)
        rows.append(dict(file=f['file'],bytes=path.stat().st_size,sha256=actual))
        p.write(p.HERE/'model_verification_progress.json',dict(completed=len(rows),target=len(rec['files']),bytes=sum(r['bytes'] for r in rows),seconds=time.monotonic()-begun))
    frozen=p.read(p.ORIGINAL/'source_snapshot.json')
    for relative,expected in frozen.items():assert p.sha(p.ORIGINAL/relative)==expected,relative
    p.write(p.HERE/'source_integrity.json',dict(passed=True,checkpoint_sha256=p.EXPECTED,model_receipt_sha256=p.sha(receipt),repo=rec['repo'],revision=rec['revision'],files=rows,source_code=frozen,seconds=time.monotonic()-begun,no_downloads=True,gpu_calls=0))
    print('MODEL_AND_FIXED_C_SOURCE_HASH_PASSED',len(rows),len(frozen),flush=True)
if __name__=='__main__':main()
