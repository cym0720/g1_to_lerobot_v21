"""CPU evidence. Production tensor core + source-extracted native methods,
small synthetic coupled-attention host (NOT actual PI05 or HF model)."""
import ast
from pathlib import Path
from types import SimpleNamespace as NS
import math
from typing import Optional
import time
import copy
import numpy as np
import pytest
import torch
from torch import nn, Tensor
import torch.nn.functional as F
import jax
import jax.numpy as jnp
from openpi.models import rolling_instant as jroll
from openpi.models_pytorch import rolling_rtc as roll
from openpi.models_pytorch.pretrained import load_converted, UNUSED_EXPERT_HEAD
from openpi_client.rolling_rtc_protocol import H,C,K,Request,SessionStore
from test_v5 import ROOT
from test_v52_clients import Oracle, obs, test_real_websocket_native_client as ws_case, test_real_zmq_rail_bridge as rail_case

SRC=ROOT/'openpi/src/openpi'

def definitions(path,names,scope):
    """Execute exact source definitions only to isolate missing HF/Flax deps."""
    tree=ast.parse(path.read_text()); nodes=[n for n in tree.body if getattr(n,'name',None) in names]
    assert {n.name for n in nodes}==set(names)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),scope)
    return scope

scope=definitions(SRC/'models_pytorch/pi0_pytorch.py',{'get_safe_dtype','create_sinusoidal_pos_embedding','sample_beta','make_att_2d_masks','PI0Pytorch'},dict(torch=torch,nn=nn,Tensor=Tensor,F=F,math=math))
Native=scope['PI0Pytorch']; embed=scope['create_sinusoidal_pos_embedding']
Norm=definitions(SRC/'models_pytorch/transformers_replace/models/gemma/modeling_gemma.py',{'GemmaRMSNorm'},dict(torch=torch,nn=nn,Optional=Optional))['GemmaRMSNorm']

class Host(nn.Module):
    def __init__(self,w=16):
        super().__init__();self.img=nn.Linear(3,w);self.lang=nn.Embedding(20,w);self.q=nn.Linear(w,w);self.k=nn.Linear(w,w);self.v=nn.Linear(w,w);self.out=nn.Linear(w,w)
        self.norm=Norm(w,cond_dim=w);self.final=Norm(w,cond_dim=w)
        self.paligemma=NS(language_model=NS(layers=[NS(self_attn=NS(q_proj=self.q))],config=NS()))
        self.gemma_expert=NS(model=NS(config=NS()))
        self.calls=[]
    def embed_image(self,x):return self.img(x)
    def embed_language_tokens(self,x):return self.lang(x)
    def forward(self,attention_mask,position_ids,inputs_embeds,use_cache,adarms_cond=None,past_key_values=None):
        p,s=inputs_embeds;self.calls.append((s is not None,use_cache))
        if s is None:
            return [p,None],(self.k(p),self.v(p))
        n,g=self.norm(s,adarms_cond[1]);q=self.q(n);ks,vs=self.k(n),self.v(n)
        kp,vp=past_key_values if p is None else (self.k(p),self.v(p))
        keys=torch.cat([kp,ks],1);values=torch.cat([vp,vs],1)
        logits=q@keys.transpose(1,2)/math.sqrt(q.shape[-1]);mask=attention_mask[:,0,-s.shape[1]:,:]
        y=torch.softmax(logits+mask,-1)@values
        y=s+g*self.out(y);y,_=self.final(y,adarms_cond[1]);return [p,y],None

class TinyNative(Native):
    def __init__(self,config):
        nn.Module.__init__(self);self.config=config;self.pi05=True;self.gradient_checkpointing_enabled=False
        self.paligemma_with_expert=Host();self.action_in_proj=nn.Linear(32,16);self.action_out_proj=nn.Linear(16,32);self.time_mlp_in=nn.Linear(16,16);self.time_mlp_out=nn.Linear(16,16)
    def _preprocess_observation(self,o,*,train=True):
        return o.images,o.image_masks,o.tokenized_prompt,o.tokenized_prompt_mask,o.state

TinyRolling=definitions(SRC/'models_pytorch/rolling_pi05.py',{'RollingPI05'},dict(PI0Pytorch=TinyNative,torch=torch,F=F,roll=roll,H=H,C=C,K=K,create_sinusoidal_pos_embedding=embed))['RollingPI05']

def config():return NS(pi05=True,action_horizon=50,action_dim=32,rolling_prefix_steps=10,rtc_training_max_delay=10,paligemma_variant='gemma_2b',action_expert_variant='gemma_300m',rolling_history_full_probability=.7,rolling_history_empty_probability=.1,rolling_staircase_probability=.5)

def sample(b=2,delay=6):
    return NS(images=[torch.randn(b,3,3)],image_masks=[torch.ones(b,dtype=torch.bool)],tokenized_prompt=torch.randint(20,(b,4)),tokenized_prompt_mask=torch.ones(b,4,dtype=torch.bool),state=torch.randn(b,32),rolling_delay=torch.full((b,),float(delay)),action_history_valid=torch.ones(b,H,dtype=torch.bool))


def test_torch_jax_schedule_and_mask_parity():
    for a,b in zip(roll.schedule(),jroll.schedule()):np.testing.assert_array_equal(a.numpy(),np.asarray(b))
    pairs=[(d,h) for d in range(11) for h in range(11-d)]
    d,h=map(torch.tensor,zip(*pairs));mask=roll.context_valid(torch.ones(len(d),C,dtype=torch.bool),d,h)
    np.testing.assert_array_equal(mask.numpy(),np.asarray(jroll.context_valid(jnp.ones((len(d),C),bool),jnp.array(d.numpy()),jnp.array(h.numpy()))))
    pv=torch.rand(len(d),9)>.25;av=torch.cat([mask,torch.ones(len(d),40,dtype=torch.bool)],1);av[::3,-4:]=False
    for a,b in zip(roll.attention_layout(pv,av),jroll.attention_layout(jnp.array(pv.numpy()),jnp.array(av.numpy()))):np.testing.assert_array_equal(a.numpy(),np.asarray(b))

@pytest.mark.parametrize('g',roll.GROUP_COUNTS)
def test_grouped_sampler_and_actual_tiny_forward_backward(g):
    torch.manual_seed(4);m=TinyRolling(config());o=sample();a=torch.randn(2,H,32);noise=torch.randn_like(a)
    torch.manual_seed(10);t=roll.grouped_times(m.sample_time,2,g,a.device)
    assert t.shape==(2,40) and torch.all(t[:,1:]>=t[:,:-1]);assert (t>=.001).all() and (t<=1).all()
    if g==1:
        torch.manual_seed(10);torch.testing.assert_close(t[:,0],m.sample_time(2,a.device),atol=0,rtol=0)
    t=torch.cat([torch.zeros(2,10),t],1);loss=m(o,a,noise=noise,time=t,history_lengths=torch.tensor([4,0]))
    assert loss.shape==a.shape and not loss[:,:10].any();loss.mean().backward()
    assert m.action_in_proj.weight.grad is not None and all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


def test_training_times_cover_cold_warm():
    torch.manual_seed(17);t=roll.training_times(TinyRolling(config()).sample_time,4096,'cpu')
    w,_,c=roll.schedule();assert (t[:,:10]==0).all()
    for row in [w,*c[:-1]]: assert (t==row).all(1).any()


def test_clean_mask_loss_jax_parity_and_gradient():
    torch.manual_seed(12);p=torch.randn(2,H,32,requires_grad=True);y=torch.randn_like(p);valid=torch.ones(2,H,dtype=torch.bool);valid[0,44:]=False;t=roll.schedule()[0].expand(2,H)
    loss=roll.masked_velocity_mse(p,y,valid,t)
    np.testing.assert_allclose(loss.detach().mean(-1).numpy(),np.asarray(jroll.masked_velocity_mse(jnp.array(p.detach().numpy()),jnp.array(y.detach().numpy()),jnp.array(valid.numpy()),jnp.array(t.numpy()))),rtol=2e-6,atol=2e-6)
    loss.mean().backward();assert not p.grad[:,:C].any() and not p.grad[0,44:].any()
    q=p.detach().clone();q[:,:C]=float('nan');assert torch.isfinite(roll.masked_velocity_mse(q,y,valid,t)).all()


def test_native_scalar_token_full_field_and_gradients():
    torch.manual_seed(5);native=TinyNative(config());m=TinyRolling(config());m.load_state_dict(native.state_dict(),strict=True)
    o=sample(delay=0);a=torch.randn(2,H,32);noise=torch.randn_like(a);t=torch.tensor([.2,.8]);z=t[:,None,None]*noise+(1-t[:,None,None])*a
    base=native(o,a,noise=noise,time=t)
    token=m.rolling_velocity(o,z,t[:,None].expand(2,H),o.action_history_valid,prefix=m.rolling_prefix(o))
    loss=(token-(noise-a)).square();torch.testing.assert_close(base,loss,atol=1e-6,rtol=1e-5)
    base.mean().backward();loss.mean().backward()
    for (ka,pa),(kb,pb) in zip(native.named_parameters(),m.named_parameters(),strict=True):
        assert ka==kb;torch.testing.assert_close(pa.grad,pb.grad,atol=2e-6,rtol=2e-5)
    assert set(native.state_dict())==set(m.state_dict())

@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_actual_adarmsnorm_scalar_and_token_broadcast(dtype):
    torch.manual_seed(4);n=Norm(16,cond_dim=16);nn.init.normal_(n.dense.weight,std=.1);x=torch.randn(2,7,16).to(dtype);t=torch.randn(2,16)
    a,g=n(x,t);b,h=n(x,t[:,None,:].expand(2,7,16));torch.testing.assert_close(a,b);torch.testing.assert_close(g.expand_as(h),h)
    with pytest.raises(ValueError):n(x,torch.randn(2,3,16).to(dtype))
    assert embed(torch.rand(2,50),16,.004,4.,device=x.device).shape==(2,50,16)

@pytest.mark.parametrize('d,h',[(0,0),(0,10),(4,3),(10,0)])
def test_joint_cached_and_context_grad(d,h):
    torch.manual_seed(6);m=TinyRolling(config()).eval();o=sample(delay=d);valid=torch.arange(H)[None,:].expand(2,H)>=10-d-h;z=torch.randn(2,H,32,requires_grad=True);t=roll.schedule()[0].expand(2,H)
    nn.init.normal_(m.paligemma_with_expert.norm.dense.weight,std=.1)
    full=m.rolling_velocity(o,z,t,valid,prefix=m.rolling_prefix(o));cache=m.rolling_prefix_cache(o);snap=[x.clone() for x in cache[1]]
    cached=m.rolling_velocity(o,z,t,valid,prefix_cache=cache);torch.testing.assert_close(full[:,10:],cached[:,10:]);assert all(torch.equal(a,b) for a,b in zip(snap,cache[1]))
    full[:,10:].square().mean().backward();assert torch.isfinite(z.grad).all();assert not z.grad[~valid].any()
    if h+d:assert z.grad[:,:10].abs().sum()>0


def test_100_torch_rolls_nfe_reset_no_alias_and_jax_parity():
    torch.manual_seed(4);prev=None;jprev=None;calls=[]
    for n in range(101):
        target=torch.arange(n*C-C,n*C+40,dtype=torch.float32)[None,:,None]/100
        def predict(z,t):
            calls.append(1);return torch.where(t[...,None]>0,(z-target)/t[...,None].clamp_min(1e-6),float('nan'))
        noise=torch.randn(1,H if prev is None else C,1)
        out,new=roll.update(predict,noise,prev_latent=prev)
        jtarget=jnp.asarray(target.numpy())
        jo,jnew=jroll.update(lambda z,t:jnp.where(t[...,None]>0,(z-jtarget)/jnp.maximum(t[...,None],1e-6),jnp.nan),jnp.asarray(noise.numpy()),prev_latent=jprev)
        np.testing.assert_allclose(new.numpy(),np.asarray(jnew),atol=3e-6,rtol=1e-6)
        torch.testing.assert_close(out,target[:,10:20],atol=2e-6,rtol=1e-6)
        snap=new.clone();out.fill_(999);assert torch.equal(snap,new)
        if prev is not None:assert torch.equal(new[:,:10],prev[:,10:20])
        prev,jprev=new,jnew
    assert len(calls)==104
    with pytest.raises(ValueError):roll.update(predict,torch.randn(1,9,1),prev_latent=prev)


def test_tiny_optimizer_checkpoint_and_sampling_lifecycle(tmp_path):
    import safetensors.torch
    torch.manual_seed(8);m=TinyRolling(config());o=sample();a=torch.randn(2,H,32);optim=torch.optim.AdamW(m.parameters(),lr=.001)
    m(o,a).mean().backward();before=m.action_out_proj.weight.detach().clone();optim.step();assert not torch.equal(before,m.action_out_proj.weight)
    f=tmp_path/'model.safetensors';safetensors.torch.save_model(m,f);n=TinyRolling(config());safetensors.torch.load_model(n,f,strict=True)
    m.eval();n.eval();o.rolling_delay.zero_();noise=torch.randn(2,H,32)
    a,c=m.sample_actions_rolling('cpu',o,noise=noise);b,d=n.sample_actions_rolling('cpu',o,noise=noise);torch.testing.assert_close(a,b);torch.testing.assert_close(c,d)
    o.rolling_delay.fill_(6);warm=torch.randn(2,C,32);m.paligemma_with_expert.calls.clear();a,c2=m.sample_actions_rolling('cpu',o,noise=warm,prev_latent=c)
    assert m.paligemma_with_expert.calls==[(False,True),(True,False)] and torch.equal(c2[:,:10],c[:,10:20])
    with pytest.raises(RuntimeError):m.sample_actions('cpu',o)


def test_pretrained_conversion_tied_and_rejects_unmapped():
    class M(nn.Module):
        def __init__(self):
            super().__init__();self.a=nn.Linear(2,2,bias=False);self.b=nn.Linear(2,2,bias=False);self.b.weight=self.a.weight;self.c=nn.Linear(2,2,bias=False)
    m=M();weights={'a.weight':torch.ones(2,2),'c.weight':torch.full((2,2),3.)};report=load_converted(m,weights)
    assert report['tied_aliases']==['b.weight'] and torch.equal(m.a.weight,weights['a.weight'])
    for wrong in [{'a.weight':weights['a.weight']},{**weights,'extra':torch.ones(1)},{**weights,'c.weight':torch.ones(3,2)},{**weights,'b.weight':torch.zeros(2,2)}]:
        with pytest.raises(ValueError):load_converted(m,wrong)


def test_unused_expert_head_exact_allowlist():
    m=nn.Module();m.paligemma_with_expert=nn.Module();m.paligemma_with_expert.gemma_expert=nn.Module();m.paligemma_with_expert.gemma_expert.lm_head=nn.Linear(2,3,bias=False);m.active=nn.Linear(2,2)
    w={k:v.clone() for k,v in m.state_dict().items() if k!=UNUSED_EXPERT_HEAD};report=load_converted(m,w)
    assert report['host_only_unused_keys']==[UNUSED_EXPERT_HEAD] and not m.state_dict()[UNUSED_EXPERT_HEAD].any()

# Actual Policy._infer_rolling source, Torch branch and real SessionStore.
# Only Observation construction and the velocity field are synthetic.
method=next(n for node in ast.parse((SRC/'policies/policy.py').read_text()).body if isinstance(node,ast.ClassDef) and node.name=='Policy' for n in node.body if isinstance(n,ast.FunctionDef) and n.name=='_infer_rolling')
ns=dict(torch=torch,np=np,jax=jax,jnp=jnp,time=time,C=C,Request=Request,_model=NS(Observation=NS(from_dict=lambda d:NS(**d))))
exec(compile(ast.Module(body=[method],type_ignores=[]),'policy.py','exec'),ns)

class TorchOracle(Oracle):
    _infer_rolling=ns['_infer_rolling']
    def __init__(self):
        super().__init__();self._rolling_sessions=self.sessions;self._is_pytorch_model=True;self._pytorch_device='cpu';self._metadata={'rolling_rtc':{'policy_hz':50.}}
        self._input_transform=lambda x:{'state':x['observation/state']}
        self._output_transform=lambda x:{'actions':x['actions'][:,:16]}
        self._sample_actions_rolling=self.generate
    def generate(self,device,o,*,prev_latent,prefix_valid,**kw):
        k=int(o.state[0,0]+o.rolling_delay[0]);self.requests.append(k)
        target=torch.arange(k-C,k+40,dtype=torch.float32)[None,:,None].expand(1,H,32).clone();target[:,:,16:]=0
        return roll.update(lambda z,t:torch.where(t[...,None]>0,(z-target)/t[...,None].clamp_min(1e-6),0.),torch.zeros(1,H if prev_latent is None else C,32),prev_latent=prev_latent,prefix_valid=prefix_valid)
    def infer(self,data):return self._infer_rolling(data)

@pytest.mark.parametrize('mode',['sync','async'])
def test_torch_through_both_transport_paths(mode):
    ws_case(mode,oracle_cls=TorchOracle);rail_case(mode,oracle_cls=TorchOracle)


def test_nonfinite_future_rejected_without_mutating_previous():
    p=torch.zeros(1,H,32);snap=p.clone()
    with pytest.raises(FloatingPointError):roll.update(lambda z,t:torch.full_like(z,float('nan')),torch.zeros(1,C,32),prev_latent=p)
    assert torch.equal(p,snap)


def test_torch_checkpoint_contract_precision_and_stats(tmp_path):
    import json
    from openpi.models_pytorch.pretrained import checkpoint_metadata, validate_torch_checkpoint
    cfg=NS(pytorch_training_precision='bfloat16',model=config());data=NS(asset_id='test')
    stats=tmp_path/'test'/'norm_stats.json';stats.parent.mkdir();stats.write_text('{}')
    (tmp_path/'rolling_torch_contract.json').write_text(json.dumps(checkpoint_metadata(cfg,tmp_path,data)))
    validate_torch_checkpoint(cfg,tmp_path,data)
    cfg.pytorch_training_precision='float32'
    with pytest.raises(ValueError):validate_torch_checkpoint(cfg,tmp_path,data)
    cfg.pytorch_training_precision='bfloat16';stats.write_text('{"changed":true}')
    with pytest.raises(ValueError):validate_torch_checkpoint(cfg,tmp_path,data)

@pytest.mark.parametrize('nfe',[1,2,4,8])
def test_fresh_control_matches_oracle_no_cached_future(nfe):
    goal=torch.arange(H,dtype=torch.float32)[None,:,None];context=goal[:,:C].clone();calls=[]
    def field(z,t):
        calls.append(1);assert torch.equal(z[:,:C],context)
        return torch.where(t[...,None]>0,(z-goal)/t[...,None].clamp_min(1e-6),float('nan'))
    out=roll.fresh(field,torch.randn(1,H,1),context,nfe=nfe)
    torch.testing.assert_close(out,goal[:,C:2*C]);assert len(calls)==nfe
