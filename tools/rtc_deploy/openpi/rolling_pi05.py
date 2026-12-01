"""Thin parameter-preserving OpenPI PyTorch host adapter."""
import torch
import torch.nn.functional as F
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch, create_sinusoidal_pos_embedding
from openpi.models_pytorch import rolling_rtc as roll
from openpi_client.rolling_rtc_protocol import H, C, K


class RollingPI05(PI0Pytorch):
    def __init__(self, config):
        if (config.pi05, config.action_horizon, config.action_dim, config.rolling_prefix_steps, config.rtc_training_max_delay) != (True,H,32,C,C):
            raise ValueError('V6 requires pi05 H=50 D=32 C=10, trained RTC')
        if (config.paligemma_variant,config.action_expert_variant) != ('gemma_2b','gemma_300m'):
            raise ValueError('V6 Torch supports native full-FT variants, not JAX LoRA')
        super().__init__(config)
        self.rolling_prefix_steps = C
        self.action_horizon = H
        self.action_dim = config.action_dim

    def rolling_velocity(self, observation, z, time, action_valid, *, prefix=None, prefix_cache=None):
        """Same layout, time embedding and head for joint and cached forward."""
        if (prefix is None) == (prefix_cache is None):
            raise ValueError('provide exactly one prefix or prefix_cache')
        suffix, _, _, cond = self.embed_suffix(observation.state, z, time)
        # Separate physical observation offset; same parameter-free formula as V5.2.
        r = (torch.arange(H, device=z.device, dtype=torch.float32)[None,:]-C)/C
        delay = observation.rolling_delay.float().reshape(-1,1)/C
        def phase(x):
            return create_sinusoidal_pos_embedding(x, suffix.shape[-1], .5, 8., device=z.device)
        suffix = suffix + (.1*(phase(r+delay)-phase(r))).to(suffix.dtype)
        host = self.paligemma_with_expert
        dtype = host.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype
        suffix = suffix.to(dtype)
        if prefix_cache is None:
            pe, pm = prefix
            pp,ap,pa,aa = roll.attention_layout(pm,action_valid)
            mask = torch.cat([F.pad(pa,(0,H)),aa],dim=1)
            (_,out),_ = host.forward(attention_mask=self._prepare_attention_masks_4d(mask), position_ids=torch.cat([pp,ap],1), inputs_embeds=[pe.to(dtype),suffix], use_cache=False, adarms_cond=[None,cond])
        else:
            pm,kv = prefix_cache
            _,ap,_,aa = roll.attention_layout(pm,action_valid)
            host.gemma_expert.model.config._attn_implementation = 'eager'
            (_,out),_ = host.forward(attention_mask=self._prepare_attention_masks_4d(aa),position_ids=ap,past_key_values=kv,inputs_embeds=[None,suffix],use_cache=False,adarms_cond=[None,cond])
        return self.action_out_proj(out[:,-H:].to(self.action_out_proj.weight.dtype)).float()

    def rolling_prefix(self, observation, *, train=False):
        images, masks, tokens, token_mask, _ = self._preprocess_observation(observation, train=train)
        pe,pm,_ = self.embed_prefix(images,masks,tokens,token_mask)
        return pe,pm

    def rolling_prefix_cache(self, observation):
        pe,pm = self.rolling_prefix(observation,train=False)
        host = self.paligemma_with_expert
        host.paligemma.language_model.config._attn_implementation = 'eager'
        dtype = host.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype
        pa = pm[:,:,None] & pm[:,None,:]
        _,kv = host.forward(attention_mask=self._prepare_attention_masks_4d(pa),position_ids=pm.long().cumsum(1)-1,inputs_embeds=[pe.to(dtype),None],use_cache=True)
        return pm,kv

    def forward(self, observation, actions, noise=None, time=None, *, history_lengths=None):
        """Native trainer contract [B,H,D]; deterministic overrides for testing."""
        b = actions.shape[0]
        valid = observation.action_history_valid
        delay = observation.rolling_delay
        if valid is None or delay is None or valid.shape!=(b,H) or delay.shape!=(b,) or actions.shape!=(b,H,32):
            raise ValueError('expected aligned actions, validity and physical delay')
        valid = valid.bool()
        if not torch.isfinite(delay).all() or not ((delay>=0)&(delay<=C)&(delay==delay.long())).all():
            raise ValueError('invalid observation delay')
        if not (valid[:,:C] | (torch.arange(C,device=actions.device)[None,:] < C-delay[:,None])).all() or not valid[:,C].all():
            raise ValueError('missing committed or first future action')
        if history_lengths is None:
            history_lengths = roll.sample_history_lengths(b,actions.device,self.config.rolling_history_full_probability,self.config.rolling_history_empty_probability)
        prefix_valid = roll.context_valid(valid[:,:C],delay,history_lengths)
        attention_valid = torch.cat([prefix_valid,valid[:,C:]],1)
        if time is None:
            time = roll.training_times(self.sample_time, b, actions.device,
                exact_probability=self.config.rolling_exact_schedule_probability,
                single_group_probability=self.config.rolling_single_group_probability)
        if time.shape!=(b,H) or not (time[:,:C]==0).all() or not ((time[:,C:]>0)&(time[:,C:]<=1)).all():
            raise ValueError('expected clean context and positive future flow time')
        if noise is None:
            noise = self.sample_noise(actions.shape,actions.device)
        z,target = roll.training_input(actions,noise,time,attention_valid)
        pred = self.rolling_velocity(observation,z,time,attention_valid,prefix=self.rolling_prefix(observation,train=self.training))
        return roll.masked_velocity_mse(pred,target,valid,time)

    def sample_actions(self, *args, **kwargs):
        raise RuntimeError("RollingPI05 must use sample_actions_rolling via its plan protocol")

    @torch.no_grad()
    def sample_actions_rolling(self, device, observation, *, prev_latent=None, prefix_valid=None, chunk_size=C, refinement_steps=K, noise=None):
        if (chunk_size,refinement_steps)!=(C,K) or self.training:
            raise ValueError('rolling sampling requires eval mode and fixed geometry')
        b=observation.state.shape[0]
        if observation.rolling_delay is None:
            raise ValueError('missing physical observation delay')
        if prefix_valid is None:
            prefix_valid=torch.full((b,C),prev_latent is not None,dtype=torch.bool,device=device)
        valid=torch.cat([prefix_valid,torch.ones(b,H-C,dtype=torch.bool,device=device)],1)
        cache=self.rolling_prefix_cache(observation)
        if noise is None:
            noise=self.sample_noise((b,H if prev_latent is None else C,32),device)
        return roll.update(lambda z,t:self.rolling_velocity(observation,z,t,valid,prefix_cache=cache),noise,prev_latent=prev_latent,prefix_valid=prefix_valid)

    @torch.no_grad()
    def sample_actions_fresh(self, device, observation, *, prev_latent=None, prefix_valid=None, nfe=4, noise=None):
        """Normal iterative sampling (env ROLLFLOW_WARM_NFE): restart the future
        from noise, keep the committed prefix, denoise with ``nfe`` Euler steps.
        Returns (chunk, candidate_cache) like sample_actions_rolling."""
        if self.training or nfe not in (1, 2, 4, 8):
            raise ValueError('fresh sampling requires eval mode and nfe in 1/2/4/8')
        b = observation.state.shape[0]
        if prefix_valid is None:
            prefix_valid = torch.full((b, C), prev_latent is not None, dtype=torch.bool, device=device)
        valid = torch.cat([prefix_valid, torch.ones(b, H - C, dtype=torch.bool, device=device)], 1)
        cache = self.rolling_prefix_cache(observation)
        if noise is None:
            noise = self.sample_noise((b, H, 32), device)
        if prev_latent is None:
            context = None
        else:
            context = torch.where(prefix_valid[..., None], prev_latent[:, C:2 * C],
                                  torch.zeros_like(prev_latent[:, C:2 * C]))
        z = roll.fresh(lambda z, t: self.rolling_velocity(observation, z, t, valid, prefix_cache=cache),
                       noise, context, nfe=nfe)
        return z[:, C:2 * C].clone(), z


def make_model(config):
    """One factory for training and loading; baseline remains unchanged."""
    if config.rolling_prefix_steps:
        return RollingPI05(config)
    if config.rtc_training_max_delay:
        raise NotImplementedError('standalone Torch RTC is not implemented in this fork; use rolling or native baseline')
    return PI0Pytorch(config)
