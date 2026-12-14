"""Complete read-only CPU/path/source audit before exposing a GPU job to the supervisor."""
import importlib.util
from pathlib import Path
import py_compile
import sys

import numpy as np
from PIL import Image

from common import (CAMERAS,CHECKPOINT_SHA,ENV_PYTHON,ROOT,VENDOR,dependency_identity,
                    hardware,now,read,sha,write)
from run_window import code_identity,rgb_sha


def main():
    sys.path.insert(0,str(VENDOR/'src'))
    from recamdriving.constants import TRAINING_OFFSETS_METERS
    for file in ROOT.glob('*.py'):
        py_compile.compile(str(file),doraise=True)
    for name in ('torch','torchvision','PIL','numpy','imageio','recamdriving'):
        assert importlib.util.find_spec(name),name
    contract=read(ROOT/'keep_contract.json')
    manifest=read(contract['prepared_manifest'])
    assert sha(contract['prepared_manifest'])==contract['prepared_manifest_sha256']
    assert contract['checkpoint_sha256']==CHECKPOINT_SHA
    assert len(manifest['rows'])==597 and len(contract['pairs'])==6
    seen=set()
    for pair_spec in contract['pairs']:
        path=Path(pair_spec['path'])
        assert sha(path)==pair_spec['sha256']
        pair=read(path)
        assert pair['frame_count']==len(pair['rows'])==121 and pair['lateral_offset_m']==0
        for row in pair['rows']:
            key=(row['raw'],row['camera'])
            assert row['source_timestamp_s']==row['condition_timestamp_s']
            assert row['T_source_world_from_camera']==row['T_target_world_from_camera']
            assert row['source']['rgb_sha256']!=row['condition']['rgb_sha256']
            if key in seen:continue
            seen.add(key)
            for role in ('source','condition'):
                assert sha(row[role]['path'])==row[role]['sha256']
                with Image.open(row[role]['path']) as image:
                    assert image.size==(832,480) and rgb_sha(image.convert('RGB'))==row[role]['rgb_sha256']
            assert sha(row['reference_original_path'])==row['reference_original_sha256']
            actual=np.array(Image.open(row['reference_original_path']).convert('RGB'))
            original_strip=Image.open(row['native_strip_path']).convert('RGB')
            assert rgb_sha(actual)==row['native_reference_rgb_sha256']
            assert rgb_sha(original_strip.crop(row['native_strip_crop_xyxy']))==row['native_condition_rgb_sha256']
    assert len(seen)==597
    dependencies=dependency_identity()
    specs=read(ROOT/'job_specs.json')
    for name,spec in specs.items():
        assert spec['argv'][0]==str(ENV_PYTHON)
        assert Path(spec['argv'][1]).is_file()
        assert spec['ready_files']==['recam/runner_ready.json']
    proof=dict(status='READY',code=code_identity(),dependencies=dependencies,hardware=hardware(),
        verified_original_camera_pairs=597,prepared_frames_verified=1194,pair_files_verified=6,
        same_camera_zero_translation=True,source_actual_sha_and_rgb_verified=True,
        public_training_offsets_metres=list(TRAINING_OFFSETS_METERS),requested_offset_metres=0,
        zero_offset_is_out_of_training_support=0 not in TRAINING_OFFSETS_METERS,
        keep_contract_sha256=sha(ROOT/'keep_contract.json'),created=now())
    write(ROOT/'runner_ready.json',proof)
    print('RUNNER_READY',flush=True)


if __name__=='__main__':main()
