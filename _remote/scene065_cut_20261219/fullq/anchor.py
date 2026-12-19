"""Pose-controlled ablation. Reuse the same PE answers; rectify only the fixed reference and instruction."""
from pathlib import Path
import sys, re
import cv2
import numpy as np
from lamp_geometry import pair
import bound
from bound import D,q

def reference(image,top_only):
    # Two rear-light centres measured on raw010. The left flank and the wheels are excluded.
    a,b=pair(image)
    mid=(a+b)*.5
    y,x=np.indices(image.shape[:2]).astype('float32')
    if top_only:
        yy=(y-229)*.69+49
        xx=(x-260)*.88
    else:
        yy=(y-196)*.94+mid[1]
        xx=(x-302)*(b[0]-a[0])/267.
    # Piecewise centreline on the fixed real raw010 crop. Remap this reference only.
    cx=np.interp(yy,[52,88,140,mid[1],270],[304,306,334,mid[0],349])
    crop=cv2.remap(image,(xx+cx).astype('float32'),yy,cv2.INTER_LINEAR,
                   borderMode=cv2.BORDER_CONSTANT,borderValue=(127,127,127))
    width=np.interp(yy,[52,74,108,144,166,195,258,286],[97,101,117,134,145,149,145,140])
    valid=(yy>=52)&(yy<=(145 if top_only else 282))&(abs(xx)<width)
    return np.where(valid[:,:,None],crop,127).astype('uint8')

def constrained(prompt,top_only):
    # Keep PE appearance language; known projected visibility supersedes free camera descriptors.
    if top_only:
        detail=prompt.split('reconstruct the visible sedan with ')[1].split(' with its red')[0]
        return ('Restore only the roof and rear window in the lower part of <image1>. '
                'Keep exactly the original size, bottom frame crop, frontally aligned rear view and outline. '
                'Use '+detail+' as appearance reference only. '
                'The trunk, all red lights, plates, tires and bumper are outside the image. '
                'Do not paint any red marks or reveal hidden vehicle parts. Preserve the flat neutral gray background.')
    text=prompt.replace('rear three-quarter viewing angle','straight-on rear viewing angle')
    return ('Precisely centered rear view of a sedan. Both tail lights stay level and symmetric '
            'at their original positions. No change to yaw. No side of the vehicle is visible. '+text)

def prepare(folder):
    orig=D/'pe'
    bound.prepare(orig)
    plan=q.read(orig/'manifest.json')
    photo=q.load_image(orig/'a17_fixed.png')
    plan['references']={}
    for upper,key in ((False,'a17'),(True,'a17_upper')):
        ref=folder/(key+'_reference.png')
        q.png(ref,reference(photo,upper))
        plan['references'][key]=ref.name
    for j in plan['jobs']:
        stem='raw%03d'%j['raw']
        for suffix in ('.png','.json','_support.png'):
            q.store(folder/(stem+suffix),(orig/(stem+suffix)).read_bytes())
        clipped=q.read(folder/(stem+'.json'))['clipped']
        j['prompt']=constrained(j['prompt'],clipped)
        j['layer']='a17_upper' if clipped else 'a17'
        b=j['new_source_binding']
        b['raw010_original_sha256']=b['fixed_reference_sha256']
        b['fixed_reference_sha256']=q.sha(folder/plan['references'][j['layer']])
        b['rectifier_sha256']=q.sha(Path(__file__))
    q.save(folder/'manifest.json',plan)

if __name__=='__main__':
    case=D/'anchor'
    if sys.argv[1]=='prepare':
        prepare(case)
    else:
        # Reuse the unmodified compositor, replacing the preparation callback in this process only.
        bound.prepare_base=bound.prepare
        old=bound.prepare
        def verify(folder):
            bound.prepare=old
            prepare(folder)
        bound.prepare=verify
        bound.finish(case)

