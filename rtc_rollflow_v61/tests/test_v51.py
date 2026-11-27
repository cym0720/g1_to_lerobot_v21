"""New independent checks for transfer gate and shared train/infer layout."""
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'openpi/src'),str(ROOT/'openpi/packages/openpi-client/src')]
from openpi.training.pretrained_contract import audit_flat_parameters, LORA_LEAVES
from openpi_client.rolling_rtc_protocol import action_timestamps
from openpi.models.rolling_instant import attention_layout


def test_pretrained_complete_coverage_and_lora():
    base = {'action_in_proj/kernel': np.zeros((32, 64)), 'llm/w': np.zeros((64,64))}
    assert audit_flat_parameters(base,base)['inherited_fraction'] == 1.0
    lora = {**base, **{'llm/'+k: np.zeros((64,4)) for k in LORA_LEAVES}}
    with pytest.raises(ValueError): audit_flat_parameters(lora,base)
    r = audit_flat_parameters(lora,base,allow_lora=True)
    assert r['inherited_leaves'] == len(base) and len(r['new_lora_leaves']) == len(LORA_LEAVES)


@pytest.mark.parametrize('kind',['missing','extra','shape','not_lora'])
def test_pretrained_rejects_silent_partial_load(kind):
    base = {'action_in_proj/kernel': np.zeros((32,64)), 'llm/w': np.zeros((64,64))}
    expected, loaded = dict(base), dict(base)
    if kind=='missing': loaded.pop('llm/w')
    if kind=='extra': loaded['llm/unexpected']=np.zeros(1)
    if kind=='shape': loaded['action_in_proj/kernel']=np.zeros((16,64))
    if kind=='not_lora': expected['lora_module/other_weight']=np.zeros(1)
    with pytest.raises(ValueError): audit_flat_parameters(expected,loaded,allow_lora=True)


def test_shared_attention_matches_original_prefix_lm():
    rng = np.random.default_rng(42)
    # In all 66 legal history/delay combinations and varied prefix/future padding.
    for d in range(11):
        for h in range(11-d):
            p = rng.random((2,19)) > .3
            a = np.ones((2,50),bool)
            a[:,:10-d-h]=False
            a[0,45:]=False
            pp,ap,pa,aa = map(np.asarray,attention_layout(p,a))
            full = np.concatenate([np.pad(pa,((0,0),(0,0),(0,50))),aa],axis=1)
            mask = np.concatenate([p,a],axis=1)
            ar = np.r_[np.zeros(19,bool),True,np.zeros(49,bool)].cumsum()
            reference = (ar[None,:]<=ar[:,None])[None,:,:] & mask[:,:,None] & mask[:,None,:]
            np.testing.assert_array_equal(full,reference)
            np.testing.assert_array_equal(full[:,19:,:],aa)
            np.testing.assert_array_equal(pp,np.cumsum(p,axis=1)-1)
            np.testing.assert_array_equal(ap,p.sum(axis=1)[:,None]+np.arange(50))


def test_common_timestamp_contract():
    cfg=SimpleNamespace(action_rtc_max_delay=10, action_history_steps=10, rolling_policy_hz=50., action_sequence_keys=('action',))
    ts=action_timestamps(cfg,50,50.)['action']
    np.testing.assert_allclose(ts,np.arange(-10,50)/50.)
    with pytest.raises(ValueError): action_timestamps(cfg,50,45.)
    cfg.action_rtc_max_delay=cfg.action_history_steps=0
    np.testing.assert_allclose(action_timestamps(cfg,30,45.)['action'],np.arange(30)/45.)
