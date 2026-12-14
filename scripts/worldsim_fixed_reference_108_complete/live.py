"""只读当前生成进度与保存中的调用，不启动任务。"""
from common import *

def main():
    code=f'''from pathlib import Path
import json,time
r=Path({REMOTE!r});p=json.loads((r/'run/progress_C.json').read_text());s=json.loads((r/'status.json').read_text());a=sorted((r/'run/attempts').glob('*.json'))[-1];x=json.loads(a.read_text());job=x['effective_call']['job']
print(json.dumps(dict(frames=p['frames'],generated_calls=p['generated_calls'],active_raw=job['raw'],active_layer=job['layer'],active_status=x['status'],active_age_seconds=round(time.time()-int(a.name.split('_')[0])/1e9),fallback=p['native_actor_fallback_frames'],phase=s['phase'])))'''
    x=json.loads(ssh(code));write(LOCAL/'live_progress.json',x);print(json.dumps(x,ensure_ascii=False))

if __name__=='__main__':main()
