"""Open-RAIL server adapter. Reuses OpenPI Policy transforms and model cache."""
import numpy as np

LAYOUT='teleavatar_v2_interleaved_effort'


def infer_rolling(policy, sequence):
    if len(sequence)!=1:
        raise ValueError('V5 requires exactly one time-aligned observation')
    frame=sequence[0]
    obs=frame['obs']; meta=frame['rolling_rtc']
    # Teleavatar config expects raw interleaved state (>=16), not RAIL's
    # arm14+gripper2 layout. A robot-specific observation adapter must provide it.
    contract=getattr(policy,'metadata',{}).get('rolling_rtc',{})
    layout=contract.get('action_layout',LAYOUT)
    dim=contract.get('action_dim',16)
    if frame.get('rolling_rtc_action_layout')!=layout:
        raise ValueError('expected explicit model observation/action layout')
    custom=getattr(policy,'rolling_rail_observation',None)
    if callable(custom):
        inp=dict(custom(obs))
    elif layout==LAYOUT:
        state=np.asarray(obs['state'])
        if state.ndim!=1 or state.size not in (48,62) or not np.isfinite(state).all():
            raise ValueError('expected 48D/62D interleaved Teleavatar state')
        inp={'observation/images/left_color':obs['cam.hand_left'],
             'observation/images/right_color':obs['cam.hand_right'],
             'observation/images/head_camera':obs['cam.head'],
             'observation/state':state,'prompt':obs['language'][0]}
    else:
        raise ValueError('custom policy must provide rolling_rail_observation')
    inp['rolling_rtc']=meta
    out=policy.infer(inp)
    actions=np.asarray(out['actions'],dtype=np.float32)
    if actions.shape!=(10,dim) or not np.isfinite(actions).all():
        raise ValueError('invalid rolling policy action output')
    ext={k:v for k,v in out.items() if k.startswith('roll/')}
    if out.get('action_layout') != layout:
        raise ValueError('model output layout mismatch')
    ext['action_layout']=out['action_layout']
    ext['policy_timing']=out.get('policy_timing',{})
    return {'type':'vla_action','pred_action':actions,'ref_timestamp':frame['ref_timestamp'],
            'loc_timestamp':frame['loc_timestamp'],'ext':{'rolling_rtc':ext}}


def prewarm(policy):
    """Both deployments compile the same model path before serving."""
    return policy.prewarm_rolling()
