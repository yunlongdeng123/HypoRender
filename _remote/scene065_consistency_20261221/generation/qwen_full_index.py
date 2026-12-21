"""Freeze the complete original-path index without creating dummy output frames."""
from qwen_full import CAMS, D, OUT, PROMPT, SIGMAS, SIZE, image, inputs, read, require, save, sha

def main():
    book=inputs()
    source=read(D/'qwen/inputs.json')
    recipe=dict(model='Qwen/Qwen-Image-2.1-Turbo',seed=42,sigmas=SIGMAS,steps=8,output_resolution=632,
                prompt=PROMPT,full_frame=True,images_per_call=1,source='same_camera_35k_only',reference=None,
                mask=None,pe=False,neighbours=False,history=False,recam_source='qwen',recam_condition='qwen')
    rows=[]
    for i in range(199):
        for camera in CAMS:
            r=book[camera,i]
            image(r)
            rows.append(dict(**r,output_relative=f"{camera}/raw{i:03d}.png"))
    path=OUT/'inputs_597.json'
    save(path,dict(kind='REGISTERED_INPUTS_NO_PREDICTIONS',rows=rows,route_planned='qwen',recipe=recipe,
                   canvas_wh=list(SIZE),source_manifest_sha256=source['source_manifest_sha256'],code_sha256=sha(__file__),
                   full_runner_sha256=sha(__file__.replace('qwen_full_index.py','qwen_full.py')),
                   future_manifest=str(D/'qwen/manifest.json'),future_top_level=['route','recipe','provenance',
                   'canvas_wh','source_manifest_sha256','rows'],future_row_keys=['raw','camera','source_condition_sha256',
                   'frame_path','frame_sha256','frame_rgb_sha256'],formal_generated=0,model_calls=0))
    print(path,sha(path),len(rows))
if __name__=='__main__':
    main()
