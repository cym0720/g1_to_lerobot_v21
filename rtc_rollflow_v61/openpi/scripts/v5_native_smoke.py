#!/usr/bin/env python3
"""OFFLINE only: load actual trained checkpoint; optional full model gradient."""
import argparse
import json
import time
import uuid
import numpy as np


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='pi05_teleavatar_v2_rolling_rtc');p.add_argument('--checkpoint',required=True);p.add_argument('--cycles',type=int,default=12);p.add_argument('--check-loss',action='store_true');a=p.parse_args()
    import jax
    import jax.numpy as jnp
    from openpi.training import config
    from openpi.policies.policy_config import create_trained_policy
    from openpi_client.rolling_rtc_protocol import Request
    cfg=config.get_config(a.config)
    pol=create_trained_policy(cfg,a.checkpoint)
    hz=pol.metadata['rolling_rtc']['policy_hz'];e=uuid.uuid4().hex
    obs={'observation/state':np.zeros(62,np.float32),'prompt':'offline smoke',**{'observation/images/'+key:np.zeros((224,224,3),np.uint8) for key in ['head_camera','left_color','right_color']}}
    durations=[]
    for i in range(a.cycles):
        k=i*10;d=0 if i==0 else (i-1)%11
        q=Request(e,f'{e}:{k}',i,k,k-d,k-d,k-d,(i>0,)*10,hz)
        start=time.monotonic();out=pol.infer({**obs,'rolling_rtc':q.to_dict()});durations.append((time.monotonic()-start)*1000)
        assert out['roll/nfe']==(4 if i==0 else 1) and out['roll/start_step']==k
        assert np.asarray(out['actions']).shape==(10,16) and np.isfinite(out['actions']).all()
    report={'scope':'offline native synthetic inputs, no robot','latency_ms':durations,'policy_hz':hz,'devices':[str(d) for d in jax.devices()]}
    if a.check_loss and pol._is_pytorch_model:
        raise ValueError("Torch gradient verification: use rolling_torch_preflight.py --backward")
    if a.check_loss:
        from flax import nnx
        o=cfg.model.fake_obs(1).replace(rolling_delay=jnp.array([6.]),action_history_valid=jnp.ones((1,50),bool))
        acts=cfg.model.fake_act(1)
        loss=lambda m:jnp.mean(m.compute_loss(jax.random.key(42),o,acts,train=False))
        value,grads=nnx.value_and_grad(loss)(pol._model)
        report['loss']=float(value);report['gradient_finite']=all(bool(jnp.isfinite(x).all()) for x in jax.tree.leaves(grads))
        assert np.isfinite(report['loss']) and report['gradient_finite']
    print(json.dumps(report,indent=2))

if __name__=='__main__': main()
