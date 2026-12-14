"""CPU-only sanity check of the actual35K registration inputs; no generated result is fabricated."""
import numpy as np
from PIL import Image
import pipeline as p

def main():
    rows=[]
    for raw in (0,1,56,57,119,198):
        folder=p.HERE/f'run/assets/{raw:03d}';info=p.read(folder/'original_object_postprocess.json');mapping=p.read(folder/'input_mapping.json')
        m,path=p._vehicle_module(p.DUAL,info)
        with Image.open(folder/'a20_model.png') as im:primary=np.asarray(im.convert('RGBA')).copy()
        with Image.open(folder/'native_a20_rgba.png') as im:native=np.asarray(im.convert('RGBA')).copy()
        if mapping['empty_native_8bit']:
            rows.append(dict(raw=raw,empty_native_8bit=True));continue
        try:
            source_lamps,_=m.landmarks(primary)
            native_lamps,_=m.landmarks(native)
            fit=m.fit(primary,primary,**({'keep_native_upper':info['layer']=='roi'} if 'keep_native_upper' in p.inspect.signature(m.fit).parameters else {}))
            rows.append(dict(raw=raw,branch=info['layer'],passed=True,source_lamps=source_lamps.tolist(),native_lamps=native_lamps.tolist(),self_scale=fit[0],self_shift=fit[1].tolist(),pipeline_sha256=p.sha(path)))
        except ValueError as e:rows.append(dict(raw=raw,branch=info['layer'],passed=False,failure=str(e),pipeline_sha256=p.sha(path)))
    p.write(p.HERE/'cpu_registration_input_audit.json',dict(checkpoint_sha256=p.EXPECTED,rows=rows,gpu_calls=0,model_calls=0,scope='Input landmark/identity registration feasibility only, no newQwen output or quality claim'))
    print(rows,flush=True)
if __name__=='__main__':main()
