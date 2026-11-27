#!/usr/bin/env python3
"""Offline held-out episode replay. No driver; no expert future fed to policy.
NPZ fields: state[N,48 or 62], head/left/right[N,H,W,3] RGB uint8,
actions[N,16] canonical absolute joint targets + gripper effort, policy_hz scalar.
One episode per NPZ; pre-action observations, no frame/command time mismatch.
Compare rolling with a separately fine-tuned native policy using identical NPZ,
seed, normalization and split. Recorded observations are not closed-loop feedback.
"""
import argparse
import json
import time
import uuid
from pathlib import Path
import numpy as np


def metrics(pred, target, chunk=10):
    pred, target = np.asarray(pred,dtype=np.float64), np.asarray(target,dtype=np.float64)
    if pred.shape != target.shape or pred.ndim != 2 or pred.shape[1] != 16 or not len(pred) or len(pred)%chunk:
        raise ValueError('expected aligned whole blocks of canonical 16D commands')
    if not np.isfinite(pred).all() or not np.isfinite(target).all():
        raise ValueError('nonfinite trajectory')
    err=pred-target; arms=np.r_[0:7,8:15]; grips=[7,15]
    boundaries=np.arange(chunk,len(pred),chunk)
    rms=lambda x:float(np.sqrt(np.mean(x*x)))
    per_block=[rms(v[:,arms]) for v in err.reshape(-1,chunk,16)]
    jump=(pred[boundaries]-pred[boundaries-1])-(target[boundaries]-target[boundaries-1])
    return {'policy_steps':len(pred),'joint_rmse_rad':rms(err[:,arms]),'gripper_rmse_Nm':rms(err[:,grips]),
            'joint_rmse_by_block_rad':per_block,'per_dimension_rmse':np.sqrt(np.mean(err**2,axis=0)).tolist(),
            'boundary_joint_jump_error_rad':rms(jump[:,arms]) if len(jump) else None,
            'boundary_gripper_jump_error_Nm':rms(jump[:,grips]) if len(jump) else None}


def fresh_conditioned(policy, inp, delay, previous, nfe):
    """Offline same-checkpoint control: no persistent noisy future, no GT prefix."""
    import torch
    import jax
    from openpi.models.model import Observation
    from openpi.models_pytorch import rolling_rtc as roll
    if not policy._is_pytorch_model or not 1 <= nfe <= 8:
        raise ValueError('conditional fresh comparison requires Torch and NFE=1..8')
    model=policy._model;device=policy._pytorch_device
    data=policy._input_transform(dict(inp));data['rolling_delay']=np.float32(delay)
    data=jax.tree.map(lambda x:torch.as_tensor(np.asarray(x).copy(),device=device)[None,...],data)
    obs=Observation.from_dict(data)
    with torch.no_grad():
        noise=model.sample_noise((1,50,32),device)
        valid=torch.ones(1,50,dtype=torch.bool,device=device)
        if previous is None:valid[:,:10]=False
        cache=model.rolling_prefix_cache(obs)
        clean=roll.fresh(lambda z,t:model.rolling_velocity(obs,z,t,valid,prefix_cache=cache),noise,previous,nfe=nfe)
        clean[:,:,16:]=0.
        out=policy._output_transform({'state':data['state'][0].detach().float().cpu().numpy(),'actions':clean[0].float().cpu().numpy()})
        return out,clean


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True);p.add_argument('--checkpoint',required=True)
    p.add_argument('--episode',required=True,type=Path);p.add_argument('--prompt',required=True)
    p.add_argument('--mode',choices=['rolling','fresh','conditional-fresh'],default='rolling')
    p.add_argument('--fresh-nfe',type=int,choices=[1,2,4,8],default=4)
    p.add_argument('--delay',type=int,default=0);p.add_argument('--seed',type=int,default=0)
    p.add_argument('--out',required=True,type=Path);p.add_argument('--max-blocks',type=int)
    a=p.parse_args()
    if not 0<=a.delay<=10 or (a.mode=='fresh' and a.delay):p.error('delay 0..10; fresh baseline requires 0')
    if a.max_blocks is not None and a.max_blocks<1:p.error('max-blocks must be positive')
    from openpi.training import config
    from openpi.policies.policy_config import create_trained_policy
    from openpi_client.rolling_rtc_protocol import Request
    import jax
    with np.load(a.episode,allow_pickle=False) as data:
        state,actions=data['state'],data['actions'];hz=float(data['policy_hz'])
        images={key:data[name] for key,name in [('head_camera','head'),('left_color','left'),('right_color','right')]}
    if state.ndim!=2 or state.shape[1] not in (48,62) or actions.shape!=(len(state),16) or not np.isfinite(state).all() or not np.isfinite(actions).all() or not np.isfinite(hz) or hz<=0:
        raise ValueError('invalid aligned episode')
    if any(x.ndim!=4 or x.shape[0]!=len(state) or x.shape[-1]!=3 or x.dtype!=np.uint8 for x in images.values()):raise ValueError('expected aligned RGB uint8 frames')
    cfg=config.get_config(a.config);rolling=bool(cfg.model.rolling_prefix_steps)
    if rolling!=(a.mode!='fresh'):raise ValueError('recipe/mode mismatch')
    policy=create_trained_policy(cfg,a.checkpoint)
    # Policy owns this RNG; fixed seed only for reproducible offline replay.
    if policy._is_pytorch_model:
        import torch
        torch.manual_seed(a.seed)
    else:
        policy._rng=jax.random.key(a.seed)
    if rolling and not np.isclose(policy.metadata['rolling_rtc']['policy_hz'],hz,rtol=0,atol=1e-6):raise ValueError('episode FPS mismatch')
    e=uuid.uuid4().hex;pred=[];lat=[];previous=None;nfes=[]
    blocks=min(len(state)//10,a.max_blocks or len(state)//10)
    for b in range(blocks):
        k=b*10;d=0 if b==0 else a.delay;o=k-d
        inp={'observation/state':state[o].copy(),'prompt':a.prompt,**{'observation/images/'+key:val[o].copy() for key,val in images.items()}}
        if a.mode=='rolling':
            req=Request(e,f'{e}:{k}',b,k,o,o,o,(b>0,)*10,hz)
            inp['rolling_rtc']=req.to_dict()
        start=time.perf_counter()
        if a.mode=='conditional-fresh':
            result,previous=fresh_conditioned(policy,inp,d,previous,a.fresh_nfe)
        else:
            result=policy.infer(inp)
        lat.append((time.perf_counter()-start)*1000)
        nfes.append(a.fresh_nfe if a.mode=='conditional-fresh' else result.get('roll/nfe'))
        y=np.asarray(result['actions'],np.float32)
        if y.ndim!=2 or y.shape[1]!=16 or len(y)<10 or (rolling and len(y)!=10) or not np.isfinite(y).all():raise ValueError('unexpected model output')
        if a.mode=='rolling' and (result['roll/start_step']!=k or result['roll/nfe']!=(4 if b==0 else 1)):raise ValueError('rolling protocol mismatch')
        pred.append(y[:10])
    if not pred:raise ValueError('episode shorter than 10 steps')
    y=np.concatenate(pred);report=metrics(y,actions[:len(y)])
    report.update(scope='offline replay; recorded observations, not closed-loop execution',config=a.config,checkpoint=a.checkpoint,episode=str(a.episode),mode=a.mode,delay=a.delay,policy_hz=hz,seed=a.seed,latency_ms=lat,nfe=nfes)
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

if __name__=='__main__':main()
