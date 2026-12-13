"""GPU生成期间先取回冻结输入和已保存预测，正式完成后停止。"""
import traceback
from content_cache import *

def main():
    while True:
        write(LOCAL/'prefetch_state.json',dict(phase='SYNCHRONIZING',pid=os.getpid(),updated_unix=time.time()))
        rows=inventory();synchronize(rows)
        remote=json.loads(ssh(f"from pathlib import Path\nimport json\nprint(Path({REMOTE!r},'status.json').read_text())"))
        phase='DONE' if remote['phase']=='GENERATION_AND_EVALUATION_COMPLETE' else 'WAITING_NEXT_SAVED_BATCH'
        assert not remote['phase'].startswith(('FAILED','STOPPED')),remote
        write(LOCAL/'prefetch_state.json',dict(phase=phase,pid=os.getpid(),files=len(rows),remote=remote,updated_unix=time.time()))
        if phase=='DONE':break
        time.sleep(240)

if __name__=='__main__':
    try:main()
    except Exception as e:
        write(LOCAL/'prefetch_state.json',dict(phase='FAILED',pid=os.getpid(),error=repr(e),traceback=traceback.format_exc(),updated_unix=time.time()));raise
