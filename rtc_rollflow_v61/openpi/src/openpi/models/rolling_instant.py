"""Unified V5 boundary-aligned RTC + rolling FM, no new trainable weights.
Uses native Pi0.5 per-token adaRMSNorm and velocity direction epsilon-action.
The first block is known context (history + committed future), never generated.
"""
from dataclasses import dataclass
from typing import Callable
import jax
import jax.numpy as jnp
from openpi_client.rolling_rtc_protocol import H, C, K

@dataclass(frozen=True)
class RollingInstantConfig:
    chunk_size: int = C
    refinements: int = K

    def validate(self, horizon):
        if (horizon,self.chunk_size,self.refinements)!=(H,C,K):
            raise ValueError('V5 requires H=50, C=10, K=4')

# One source of truth for training and inference. No separately handwritten grids.
def schedule():
    warm = jnp.arange(K+1, dtype=jnp.float32)/K
    target = jnp.maximum(warm-1/K, 0.)
    cold = jnp.maximum(target[None,:], 1-jnp.arange(K+1,dtype=jnp.float32)[:,None]/K)
    cold = cold.at[:,0].set(0.)
    return jnp.repeat(warm,C), jnp.repeat(target,C), jnp.repeat(cold,C,axis=-1)


def sample_history_lengths(rng, *, batch_size, chunk_size=C, full_probability=.7, empty_probability=.1):
    u,p = jax.random.split(rng)
    uniform=jax.random.uniform(u,(batch_size,))
    partial=jax.random.randint(p,(batch_size,),1,chunk_size)
    return jnp.where(uniform<full_probability,chunk_size,jnp.where(uniform<full_probability+empty_probability,0,partial))


def context_valid(valid, delay, history_lengths):
    """Mask older history only. Never drop a committed future token."""
    i = jnp.arange(C)[None,:]
    boundary = C-delay.astype(jnp.int32)[:,None]
    return valid & (i >= jnp.maximum(0,boundary-history_lengths[:,None]))


GROUP_COUNTS = tuple(g for g in range(1, H-C+1) if (H-C) % g == 0)


def grouped_times(rng, *, batch_size, groups):
    """Instant-FM preset: native scalar Beta sampler, sorted per sample.
    Divisors of the 40 generated positions (the known 10 are not predicted).
    """
    if groups not in GROUP_COUNTS:
        raise ValueError("group count must divide future horizon")
    native = .001 + .999 * jax.random.beta(rng, 1.5, 1., shape=(batch_size*groups,))
    t = jnp.sort(native.reshape(batch_size, groups), axis=-1)
    return jnp.repeat(t, (H-C)//groups, axis=-1)


def training_times(rng, *, batch_size, horizon=H, chunk_size=C, refinements=K, staircase_probability=.5):
    RollingInstantConfig(chunk_size, refinements).validate(horizon)
    warm,_,cold=schedule()
    mode_key,beta_key,group_key,cold_key=jax.random.split(rng,4)
    u=jax.random.uniform(mode_key,(batch_size,1))
    group_index = jax.random.randint(group_key, (), 0, len(GROUP_COUNTS)-1)
    grouped = jax.lax.switch(group_index, tuple(
        lambda key,g=g: grouped_times(key,batch_size=batch_size,groups=g)
        for g in GROUP_COUNTS[1:]), beta_key)
    one=grouped_times(beta_key,batch_size=batch_size,groups=1)
    # 50% warm, 20% cold, 20% grouped, 10% native at default.
    a=staircase_probability; b=a+(1-a)*.4; c=b+(1-a)*.4
    cold_rows=cold[jax.random.randint(cold_key,(batch_size,),0,K)]
    random_times=jnp.concatenate([jnp.zeros((batch_size,C)),jnp.where(u<c,grouped,one)],axis=-1)
    return jnp.where(u<a,warm[None,:],jnp.where(u<b,cold_rows,random_times))


def attention_layout(prefix_valid, action_valid):
    """Pi05 prefix-LM: same masks/positions for joint and cached forwards.

    Invalid history keeps its physical slot; it cannot supply keys or queries.
    """
    prefix_pos = jnp.cumsum(prefix_valid, axis=1) - 1
    action_pos = jnp.sum(prefix_valid, axis=1)[:, None] + jnp.arange(H)[None, :]
    prefix_attn = prefix_valid[:, :, None] & prefix_valid[:, None, :]
    keys = jnp.concatenate([prefix_valid, action_valid], axis=1)
    action_attn = action_valid[:, :, None] & keys[:, None, :]
    return prefix_pos, action_pos, prefix_attn, action_attn


def masked_velocity_mse(predicted,target,valid,time):
    mask=valid & (time>0) & (jnp.arange(H)[None,:]>=C)
    p=jnp.where(mask[...,None],predicted,0.)
    y=jnp.where(mask[...,None],target,0.)
    return jnp.mean(jnp.square(p-y),axis=-1)*H/jnp.maximum(jnp.sum(mask,axis=-1,keepdims=True),1)


def update(predict:Callable,noise,*,horizon=H,chunk_size=C,refinements=K,prev_latent=None,prefix_valid=None):
    """Cold 4 evaluations, warm 1; cache is post-update, before next shift."""
    RollingInstantConfig(chunk_size,refinements).validate(horizon)
    B,N,D=noise.shape
    warm,target,cold=schedule()
    valid=jnp.zeros((B,C),bool) if prev_latent is None else jnp.ones((B,C),bool)
    if prefix_valid is not None:
        valid=prefix_valid
    if valid.shape!=(B,C):
        raise ValueError('prefix_valid must be [B,10]')
    def step(z,t,nxt):
        v=predict(z,jnp.broadcast_to(t,(B,H)))
        if v.shape!=z.shape:
            raise ValueError('velocity shape mismatch')
        dt=(nxt-t)[None,:,None]
        return jnp.where(dt!=0,z+dt*v,z)
    if prev_latent is None:
        if N!=H: raise ValueError('cold noise shape')
        z=noise.at[:,:C].set(0.)
        z=jax.lax.fori_loop(0,K,lambda i,x:step(x,cold[i],cold[i+1]),z)
    else:
        if N!=C or prev_latent.shape!=(B,H,D): raise ValueError('warm cache shape')
        z=jnp.concatenate([prev_latent[:,C:],noise],axis=1)
        z=z.at[:,:C].set(jnp.where(valid[...,None],z[:,:C],0.))
        z=step(z,warm,target)
    return z[:,C:2*C],z
