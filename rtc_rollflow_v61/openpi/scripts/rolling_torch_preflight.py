#!/usr/bin/env python3
"""Native Torch validation gate; no hardware. Use converted or trained weights.
Requires the exact OpenPI fork's transformers replacement. No checkpoint writes.
"""
import argparse
import dataclasses
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='pi05_teleavatar_v2_rolling_rtc_torch')
    p.add_argument('--weights',required=True,type=Path,help='checkpoint root containing model.safetensors')
    p.add_argument('--device',default='cuda')
    p.add_argument('--precision',choices=['float32','bfloat16'],default='bfloat16')
    p.add_argument('--forward',action='store_true')
    p.add_argument('--backward',action='store_true')
    p.add_argument('--real-batch',action='store_true',help='one real normalized LeRobot batch for backward')
    p.add_argument('--optimizer-step',action='store_true',help='optional in-memory AdamW step; no file writes, high RAM')
    p.add_argument('--atol',type=float,default=.03)
    p.add_argument('--rtol',type=float,default=.03)
    a=p.parse_args()
    if (a.real_batch or a.optimizer_step) and not a.backward:
        p.error('--real-batch/--optimizer-step require --backward')
    import torch
    import jax
    import safetensors.torch
    from openpi.models.model import Observation
    from openpi.models_pytorch.rolling_pi05 import make_model
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
    from openpi.models_pytorch import rolling_rtc as roll
    from openpi.training import config
    torch.manual_seed(42)
    cfg=config.get_config(a.config)
    mcfg=dataclasses.replace(cfg.model,dtype=a.precision)
    # Compare actual native module key and shape sets, not only source AST.
    native=PI0Pytorch(dataclasses.replace(mcfg,rolling_prefix_steps=0,rtc_training_max_delay=0))
    expected={k:tuple(v.shape) for k,v in native.state_dict().items()}
    del native
    model=make_model(mcfg)
    assert {k:tuple(v.shape) for k,v in model.state_dict().items()}==expected
    result=safetensors.torch.load_model(model,a.weights/'model.safetensors',strict=True)
    model.to(a.device).eval()
    report={'state_dict_shapes':'PASS','strict_load':str(result),'keys':len(expected),'device':a.device,'precision':a.precision,'forward':'NOT RUN','backward':'NOT RUN'}
    audit=a.weights/'conversion_audit.json'
    report['conversion_audit']=json.loads(audit.read_text()) if audit.exists() else 'UNAVAILABLE: strict reload alone does not establish source weight provenance'
    device=torch.device(a.device)
    def obs(delay,valid):
        return Observation.from_dict({'image':{k:torch.zeros(1,3,224,224,device=device) for k in ('base_0_rgb','left_wrist_0_rgb','right_wrist_0_rgb')},'image_mask':{k:torch.ones(1,dtype=torch.bool,device=device) for k in ('base_0_rgb','left_wrist_0_rgb','right_wrist_0_rgb')},'state':torch.zeros(1,32,device=device),'tokenized_prompt':torch.ones(1,mcfg.max_token_len,dtype=torch.long,device=device),'tokenized_prompt_mask':torch.ones(1,mcfg.max_token_len,dtype=torch.bool,device=device),'action_history_valid':valid,'rolling_delay':torch.tensor([delay],device=device,dtype=torch.float32)})
    if a.forward:
        with torch.no_grad():
            cases=[]
            for d,h in [(0,0),(4,3),(10,0)]:
                valid=(torch.arange(50,device=device)[None,:]>=10-d-h)
                o=obs(d,valid);z=torch.where(valid[...,None],torch.randn(1,50,32,device=device),0.);t=roll.schedule(device)[0][None,:]
                prefix=model.rolling_prefix(o);cache=model.rolling_prefix_cache(o)
                n=cache[1].get_seq_length()
                full=model.rolling_velocity(o,z,t,valid,prefix=prefix)[:,10:]
                cached=model.rolling_velocity(o,z,t,valid,prefix_cache=cache)[:,10:]
                torch.testing.assert_close(full,cached,atol=a.atol,rtol=a.rtol)
                assert cache[1].get_seq_length()==n
                cases.append({'delay':d,'history':h,'max_abs_error':float((full-cached).abs().max())})
            valid=torch.ones(1,50,dtype=torch.bool,device=device);o=obs(0,valid);z=torch.randn(1,50,32,device=device);prefix=model.rolling_prefix(o)
            s=torch.tensor([.6],device=device)
            # Compare scalar native conditioning and expanded token conditioning
            # on the exact same weights. G=1 full conditional FM is not native FM.
            v1=model.rolling_velocity(o,z,s,valid,prefix=prefix)
            v2=model.rolling_velocity(o,z,s[:,None].expand(1,50),valid,prefix=prefix)
            torch.testing.assert_close(v1,v2,atol=a.atol,rtol=a.rtol)
            report['forward']={'joint_cached':cases,'scalar_token_max_error':float((v1-v2).abs().max())}
    if a.backward:
        model.train();model.gradient_checkpointing_enable()
        if a.real_batch:
            from openpi.training import data_loader
            c=dataclasses.replace(cfg,batch_size=1,num_workers=0)
            o,acts=next(iter(data_loader.create_data_loader(c,framework='pytorch',shuffle=False,num_batches=1)))
            o=jax.tree.map(lambda x:x.to(device),o);acts=acts.to(device).float()
        else:
            valid=torch.ones(1,50,dtype=torch.bool,device=device);o=obs(6,valid);acts=torch.randn(1,50,32,device=device)
        loss=model(o,acts).mean();loss.backward()
        grads=[v.grad for v in model.parameters() if v.grad is not None]
        assert grads and torch.isfinite(loss) and all(torch.isfinite(g).all() for g in grads)
        report['backward']={'loss':float(loss.detach()),'gradient_tensors':len(grads),'real_batch':a.real_batch}
        if a.optimizer_step:
            optimizer=torch.optim.AdamW(model.parameters(),lr=1e-6)
            optimizer.step();optimizer.zero_grad(set_to_none=True)
            report['optimizer_step']='PASS (in-memory only)'
    print(json.dumps(report,indent=2))

if __name__=='__main__': main()
