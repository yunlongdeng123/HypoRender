"""Prepare a fixed text condition on CPU with the existing local Wan BF16 UMT5. No denoising."""
from pathlib import Path
import json,sys,os
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stage import E,H,M,sha,save,base,WAN,room
os.environ.update(TRANSFORMERS_OFFLINE='1',HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
import torch
from transformers import UMT5EncoderModel,UMT5Config,AutoTokenizer
from safetensors import safe_open
from safetensors.torch import save_file,load_file
caption='A realistic daytime driving camera at a suburban intersection. Continuous asphalt, lane markings, curbs and roadside details matching the visible surroundings and camera motion. Natural daylight.'
assert __debug__ and not torch.cuda.is_available() and room()>20_000_000_000
prior=H.parent/'s2_zero_20270102'
assert json.loads((prior/'preflight.json').read_bytes())['settings']['prompt']==caption
registry=json.loads((prior/'wan.json').read_bytes())
old=M/'models'/registry['model']/registry['revision']
files={r['name']:r['sha256'] for r in registry['files']}
tokenizer=AutoTokenizer.from_pretrained(str(base(WAN)/'tokenizer'),local_files_only=True)
tokens=tokenizer(caption,return_tensors='pt',truncation=True,max_length=512)
assert tokens.input_ids.shape==(1,44) and tokens.attention_mask.all()
cfg=UMT5Config.from_pretrained(str(base(WAN)/'text_encoder'),local_files_only=True)
with torch.device('meta'):
    encoder=UMT5EncoderModel(cfg)
weights={}
for k,digest in files.items():
    if not (k.startswith('text_encoder/') and k.endswith('.safetensors')):continue
    src=old/k;assert sha(src)==digest
    with safe_open(src,framework='pt',device='cpu') as f:
        for key in f.keys():
            assert key not in weights
            weights[key]=f.get_tensor(key)
if 'encoder.embed_tokens.weight' not in weights:
    assert cfg.tie_word_embeddings or torch.equal(torch.tensor(encoder.shared.weight.shape),torch.tensor(encoder.encoder.embed_tokens.weight.shape))
    weights['encoder.embed_tokens.weight']=weights['shared.weight']
print(encoder.load_state_dict(weights,strict=True,assign=True))
encoder.eval().requires_grad_(False)
assert not any(t.is_meta for t in encoder.parameters())
print('encoding',room())
with torch.inference_mode():
    y=encoder(input_ids=tokens.input_ids,attention_mask=tokens.attention_mask).last_hidden_state[0]
    assert y.dtype==torch.bfloat16 and torch.isfinite(y).all() and y.abs().max()>0
    output=torch.nn.functional.pad(y,(0,0,0,512-len(y))).contiguous()
    dest=E/'caption.safetensors'
    if dest.exists():assert torch.equal(load_file(dest)['encoded_prompt'],output)
    else:save_file({'encoded_prompt':output},str(dest))
    save(H/'prompt.json',dict(text=caption,token_count=len(y),zero_padded_shape=list(output.shape),
         text_encoder=registry['model'],source_version=registry['revision'],config=WAN,sha256=sha(dest)))
    print('ok',output.shape,room())
