"""增量取回真实完整帧；旧队列不恢复，电源由最终交付步骤处理。"""
import os,time,traceback
from common import *
from collect import collect
from report import build

def main():
    lock=LOCAL/'observer.lock'
    # 固定启动器只启动一个实例；锁中的PID供恢复时核对。
    with lock.open('x',encoding='utf-8') as f:f.write(str(os.getpid()))
    try:
        while True:
            state=json.loads(ssh(f"from pathlib import Path\nimport json,os\nr=Path({REMOTE!r});s=json.loads((r/'status.json').read_text());s['controller_alive']=Path('/proc',str(s['pid'])).exists();print(json.dumps(s))"))
            if not state['controller_alive'] and state['phase']!='GENERATION_AND_EVALUATION_COMPLETE':
                raise RuntimeError('控制器已退出：'+json.dumps(state,ensure_ascii=False))
            collect();build()
            write(LOCAL/'observer_state.json',dict(phase='COLLECTED',pid=os.getpid(),remote=state,updated_unix=time.time()))
            if state['phase']=='GENERATION_AND_EVALUATION_COMPLETE':break
            if state['phase'].startswith(('FAILED','STOPPED')):raise RuntimeError(state)
            time.sleep(180)
        write(LOCAL/'observer_state.json',dict(phase='GENERATION_COLLECTED',pid=os.getpid(),updated_unix=time.time()))
    finally:lock.unlink(missing_ok=True)

if __name__=='__main__':
    try:main()
    except Exception as e:
        write(LOCAL/'observer_state.json',dict(phase='FAILED',pid=os.getpid(),error=repr(e),traceback=traceback.format_exc(),updated_unix=time.time()))
        raise
