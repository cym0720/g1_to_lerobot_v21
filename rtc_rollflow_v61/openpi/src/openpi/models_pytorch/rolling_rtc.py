"""Tensor-only instant FM + RTC core. No model parameters, robot or JAX imports.

H=50 = 10 known-context slots + 40 generation slots. All times use OpenPI's
noise-at-one convention. Cache is post-update, before the next ten-step shift.
"""
import torch
from openpi_client.rolling_rtc_protocol import H, C, K

GROUP_COUNTS = tuple(g for g in range(1, H-C+1) if (H-C) % g == 0)


def schedule(device=None):
    warm = torch.arange(K+1, dtype=torch.float32, device=device)/K
    target = (warm-1/K).clamp_min(0)
    cold = torch.maximum(target[None, :], 1-torch.arange(K+1, device=device)[:, None]/K)
    cold[:, 0] = 0
    return tuple(x.repeat_interleave(C, dim=-1) for x in (warm, target, cold))


def context_valid(valid, delay, history_lengths):
    boundary = C-delay.long()[:, None]
    return valid & (torch.arange(C, device=valid.device)[None, :] >= (boundary-history_lengths[:, None]).clamp_min(0))


def sample_history_lengths(batch, device, full=.7, empty=.1):
    u = torch.rand(batch, device=device)
    partial = torch.randint(1, C, (batch,), device=device)
    return torch.where(u < full, C, torch.where(u < full+empty, 0, partial))


def grouped_times(sample_time, batch, groups, device):
    if groups not in GROUP_COUNTS:
        raise ValueError('group count must divide future horizon')
    # Use host sampler, not a new Beta convention. Only time samples flatten.
    return sample_time(batch*groups, device).reshape(batch, groups).sort(dim=-1).values.repeat_interleave((H-C)//groups, dim=-1)


def training_times(sample_time, batch, device, staircase_probability=.5):
    warm, _, cold = schedule(device)
    u = torch.rand(batch, 1, device=device)
    g = GROUP_COUNTS[1+int(torch.randint(len(GROUP_COUNTS)-1, ()).item())]
    a = staircase_probability
    b = a+(1-a)*.4
    c = b+(1-a)*.4
    rows = cold[torch.randint(K, (batch,), device=device)]
    random = torch.cat([torch.zeros(batch, C, device=device), torch.where(u<c, grouped_times(sample_time,batch,g,device), grouped_times(sample_time,batch,1,device))], dim=-1)
    return torch.where(u<a, warm, torch.where(u<b, rows, random))


def attention_layout(prefix_valid, action_valid):
    pp = prefix_valid.long().cumsum(1)-1
    ap = prefix_valid.long().sum(1)[:, None]+torch.arange(H, device=action_valid.device)[None, :]
    pa = prefix_valid[:, :, None] & prefix_valid[:, None, :]
    aa = action_valid[:, :, None] & torch.cat([prefix_valid, action_valid], 1)[:, None, :]
    return pp, ap, pa, aa


def masked_velocity_mse(predicted, target, valid, time):
    """[B,H,D] (native Torch trainer reduces mean); no direct context loss."""
    mask = valid & (time>0) & (torch.arange(H, device=valid.device)[None, :]>=C)
    p = torch.where(mask[..., None], predicted.float(), 0.)
    y = torch.where(mask[..., None], target.float(), 0.)
    return (p-y).square()*H/mask.sum(1).clamp_min(1)[:, None, None]


def training_input(actions, noise, time, valid):
    """Return noisy actions and the native instantaneous velocity target."""
    z = torch.where(time[..., None]==0, actions, time[..., None]*noise+(1-time[..., None])*actions)
    return torch.where(valid[..., None], z, 0.), noise-actions


def update(predict, noise, *, prev_latent=None, prefix_valid=None):
    b, n, d = noise.shape
    warm, target, cold = schedule(noise.device)
    if prefix_valid is None:
        prefix_valid = torch.full((b,C), prev_latent is not None, dtype=torch.bool, device=noise.device)
    if prefix_valid.shape != (b,C) or prefix_valid.dtype != torch.bool:
        raise ValueError('prefix_valid must be bool [B,10]')
    def step(z, t, nxt):
        velocity = predict(z, t.expand(b,H))
        if velocity.shape != z.shape:
            raise ValueError('velocity shape mismatch')
        dt = (nxt-t)[None,:,None]
        return torch.where(dt != 0, z+dt*velocity, z)
    if prev_latent is None:
        if n != H or prefix_valid.any():
            raise ValueError('cold requires H noise and no known prefix')
        z = torch.cat([torch.zeros_like(noise[:,:C]), noise[:,C:]], 1)
        for i in range(K):
            z = step(z, cold[i], cold[i+1])
    else:
        if n!=C or prev_latent.shape!=(b,H,d) or prev_latent.device!=noise.device or prev_latent.dtype!=noise.dtype:
            raise ValueError('warm cache/noise shape, dtype or device mismatch')
        z = torch.cat([prev_latent[:,C:], noise], 1)
        z = torch.cat([torch.where(prefix_valid[...,None], z[:,:C], 0.), z[:,C:]], 1)
        z = step(z,warm,target)
    if not torch.isfinite(z).all():
        raise FloatingPointError("nonfinite active rolling latent")
    # No alias between caller's executable block and persistent cache.
    return z[:,C:2*C].clone(), z


def fresh(predict, noise, context, *, nfe):
    """Offline comparison only: restart future from noise, keep known prefix."""
    b, n, d = noise.shape
    if n != H or nfe not in (1, 2, 4, 8):
        raise ValueError('fresh comparison requires H=50 and NFE=1/2/4/8')
    if context is not None and context.shape != (b,C,d):
        raise ValueError('fresh prefix shape mismatch')
    z = torch.cat([torch.zeros_like(noise[:,:C]) if context is None else context, noise[:,C:]],1)
    for i in range(nfe):
        t = torch.full((b,H), 1-i/nfe, dtype=torch.float32, device=z.device)
        t[:,:C] = 0.
        v = predict(z,t)
        if v.shape != z.shape:
            raise ValueError('velocity shape mismatch')
        z = torch.where(t[...,None]>0,z-v/nfe,z)
    if not torch.isfinite(z).all():
        raise FloatingPointError('nonfinite fresh latent')
    return z[:,C:2*C].clone()
