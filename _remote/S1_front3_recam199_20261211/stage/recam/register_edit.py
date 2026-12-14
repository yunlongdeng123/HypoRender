"""Expose only a successfully compiled adapter; full Qwen frames are checked at execution."""
import py_compile

from common import ENV_PYTHON,ROOT,now,register_spec,sha,write

for name in ('import_edit.py','run_edit_route.py','register_edit.py'):
    py_compile.compile(str(ROOT/name),doraise=True)
write(ROOT/'edit_adapter_ready.json',dict(status='READY',created=now(),
    code={name:sha(ROOT/name) for name in ('import_edit.py','run_edit_route.py')},
    requires='supervisor qwen_all completion; final 199-frame Qwen delete_qwen manifest'))
register_spec('recam_edit_front',[ENV_PYTHON,ROOT/'run_edit_route.py'],
              'recam/merged/delete_a9_qwen/CAM_FRONT/complete.json')
