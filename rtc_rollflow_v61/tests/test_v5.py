"""Independent CPU tests; the driver below is a simulator, never real ACK."""
from pathlib import Path
import sys
import json
from types import SimpleNamespace
import numpy as np
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'openpi/src'),str(ROOT/'openpi/packages/openpi-client/src'),str(ROOT/'open-rail-overlay'),str(ROOT)]
import jax
import jax.numpy as jnp
from openpi.models import rolling_instant as roll
from openpi_client.rolling_rtc_protocol import Request, SessionStore, sample_training_window, checkpoint_contract, validate_checkpoint_contract, C,H,LAYOUT
from client.core.rolling_rtc_runtime import Runtime,Receipt
from server.models.openpi.rolling_rtc_adapter import infer_rolling
from install_open_rail import patch_server


def test_protocol_identical():
    assert (ROOT/'openpi/packages/openpi-client/src/openpi_client/rolling_rtc_protocol.py').read_bytes()==(ROOT/'open-rail-overlay/client/core/rolling_rtc_protocol.py').read_bytes()


def test_window_all_delays_and_history_lengths():
    for o in range(30):
        raw=np.arange(o-10,o+50)[:,None]
        valid=raw[:,0]>=0
        for d in range(11):
            a,m,delay=sample_training_window(raw,valid,delay=d)
            assert delay==d and np.array_equal(a[:,0],np.arange(o+d-10,o+d+40))
            assert np.array_equal(m,valid[d:d+50]) and m[10-d:11].all()
    pairs=[(d,h) for d in range(11) for h in range(11-d)]
    mask=np.asarray(roll.context_valid(jnp.ones((len(pairs),10),bool),jnp.array([d for d,h in pairs]),jnp.array([h for d,h in pairs])))
    for row,(d,h) in zip(mask,pairs):
        assert row.sum()==d+h and row[10-d:].all()
        assert not row[:10-d-h].any()


def test_episode_end():
    valid=np.arange(60)<13
    raw=np.arange(60)[:,None]
    for d in range(3):
        _,m,_=sample_training_window(raw,valid,delay=d)
        assert m[10-d:11].all()
    with pytest.raises(ValueError): sample_training_window(raw,valid,delay=3)


def test_schedule_and_training_coverage():
    warm,target,cold=map(np.asarray,roll.schedule())
    assert np.array_equal(warm[::10],[0,.25,.5,.75,1])
    assert np.array_equal(cold[:,::10],[[0,1,1,1,1],[0,.75,.75,.75,.75],[0,.5,.5,.5,.75],[0,.25,.25,.5,.75],[0,0,.25,.5,.75]])
    assert np.array_equal(target,cold[-1])
    assert np.array_equal(np.r_[target[10:],np.ones(10)],warm)
    a=np.asarray(roll.training_times(jax.random.key(1),batch_size=4096))
    for row in [warm,*cold[:-1]]: assert np.any(np.all(a==row,axis=1))
    assert np.all(a[:,:10]==0) and np.all(a[:,10:]>0)


def test_masked_loss_gradient():
    pred=jnp.ones((2,50,32)); y=jnp.zeros_like(pred)
    t=jnp.broadcast_to(roll.schedule()[0],(2,50))
    valid=jnp.ones((2,50),bool).at[0,40:].set(False)
    fn=lambda p: roll.masked_velocity_mse(p,y,valid,t).mean()
    assert np.isclose(fn(pred),1.)
    g=np.asarray(jax.grad(fn)(pred))
    assert not g[:,:10].any() and not g[0,40:].any()
    assert np.isfinite(g).all()


def test_oracle_100_rolls():
    # Exact linear flow field on a known physical timeline; real JAX sampler.
    target=lambda start: jnp.arange(start-10,start+40,dtype=jnp.float32)[None,:,None]/100
    def predict(z,t,goal):
        return jnp.where(t[...,None]>0,(z-goal)/jnp.maximum(t[...,None],1e-6),0.)
    @jax.jit
    def cold(noise,goal): return roll.update(lambda z,t:predict(z,t,goal),noise)
    @jax.jit
    def warm(noise,prev,goal): return roll.update(lambda z,t:predict(z,t,goal),noise,prev_latent=prev)
    rng=jax.random.key(2)
    _,cache=cold(jax.random.normal(rng,(1,50,1)),target(0))
    np.testing.assert_allclose(cache[:,10:20],target(0)[:,10:20],atol=2e-6)
    for n in range(1,101):
        rng,sub=jax.random.split(rng)
        out,new=warm(jax.random.normal(sub,(1,10,1)),cache,target(n*10))
        np.testing.assert_allclose(out,target(n*10)[:,10:20],atol=2e-6)
        np.testing.assert_array_equal(new[:,:10],cache[:,10:20])
        cache=new


class Clock:
    def __init__(self): self.t=1_000_000_000
    def __call__(self): return self.t
    def at(self,t):
        assert t>=self.t
        self.t=int(t)


def new_runtime(mode='async'):
    c=Clock(); r=Runtime(policy_hz=50,mode=mode,clock=c)
    return c,r


def receipt(c):
    return lambda e,p,i,a,due:Receipt(e,p,i,c(),a.copy(),True)


def generate(s,req,counts):
    def f(prev):
        k=req.target_start_step
        if prev is not None: np.testing.assert_array_equal(prev[10:20,0],np.arange(k-10,k))
        counts.append(k)
        a=np.broadcast_to(np.arange(k,k+10,dtype=np.float32)[:,None],(10,16)).copy()
        z=np.broadcast_to(np.arange(k-10,k+40,dtype=np.float32)[:,None],(50,32)).copy()
        return {'actions':a,'action_layout':LAYOUT},z
    return s.transact(req,f)


def start(c,r,s,counts):
    q=r.begin(c(),0);assert q is not None
    p=generate(s,q,counts)
    c.at(c()+50_000_000);assert r.accept(q,p)
    assert r.applied_until==0
    r.tick(receipt(c),lambda p,ts:True)


def test_sync_async_identical_1000_steps():
    histories=[]
    for mode in ('sync','async'):
        c,r=new_runtime(mode);s=SessionStore();counts=[]
        start(c,r,s,counts)
        rng=np.random.default_rng(8)
        delays=set()
        for b in range(100):
            t0=r.active.start_ns; k=r.active.end
            # Initiate before a policy node. For async, vary network duration
            # within the currently estimated lead, including early arrivals.
            if mode=='async' and b<99:
                lead=min(9,r.lead_steps)
                i=10-lead
                launch=t0+i*r.period
                latency=int(rng.uniform(.15,.75)*lead*r.period)
                arrive=launch+latency
                pending=None
            for j in range(1,10):
                node=t0+j*r.period
                if mode=='async' and b<99:
                    if pending is not None and arrive<=node:
                        c.at(arrive);q,p=pending;assert r.accept(q,p);pending=None
                    if j==i:
                        c.at(node);q=r.begin(c(),k-10+j);assert q is not None
                        delays.add(q.delay)
                        p=generate(s,q,counts);pending=(q,p)
                c.at(node);r.tick(receipt(c),lambda p,ts:True)
            if b==99: break
            boundary=t0+10*r.period
            if mode=='sync':
                c.at(boundary);q=r.begin(c(),k);assert q is not None
                p=generate(s,q,counts);c.at(c()+int(rng.integers(20,95))*1_000_000);assert r.accept(q,p)
                r.tick(receipt(c),lambda p,ts:True)
            else:
                if pending is not None:
                    c.at(arrive);q,p=pending;assert r.accept(q,p)
                c.at(boundary);r.tick(receipt(c),lambda p,ts:True)
        assert counts==list(range(0,1000,10))
        assert r.applied_until==r.issued_until==1000 and r.error is None
        assert [rec.policy_step for rec in r.records]==list(range(1000))
        hist=np.asarray([rec.action[0] for rec in r.records]);np.testing.assert_array_equal(hist,np.arange(1000));histories.append(hist)
        if mode=='async': assert len(delays)>1
    np.testing.assert_array_equal(*histories)


def test_duplicate_and_wrong_parent():
    c,r=new_runtime();s=SessionStore();counts=[]
    q=r.begin(c(),0);p=generate(s,q,counts);p2=generate(s,q,counts)
    np.testing.assert_array_equal(p['actions'],p2['actions']);assert counts==[0]
    with pytest.raises(ValueError): generate(s,Request(q.episode_id,'bad',2,20,10,10,10,(True,)*10,50.),counts)
    c.at(c()+10_000_000);assert r.accept(q,p) and not r.accept(q,p2)
    assert r.applied_until==0
    r.reset();assert not r.accept(q,p)


@pytest.mark.parametrize('kind',['missing','wrong_id','changed','tracking','late'])
def test_bad_hardware_receipt(kind):
    c,r=new_runtime();s=SessionStore();q=r.begin(c(),0);r.accept(q,generate(s,q,[]))
    def bad(e,p,i,a,due):
        if kind=='missing': return None
        if kind=='late': c.at(c()+r.tol+1)
        return Receipt(e,p,i+(kind=='wrong_id'),c(),a+(kind=='changed'),kind!='tracking')
    with pytest.raises(RuntimeError): r.tick(bad,lambda p,t:True)
    assert r.error and r.issued_until==1 and r.applied_until==0


def test_missed_node_and_late_result():
    c,r=new_runtime();s=SessionStore();start(c,r,s,[])
    c.at(r.active.start_ns+2*r.period)
    with pytest.raises(RuntimeError,match='missed policy node'): r.tick(receipt(c),lambda p,t:True)
    c,r=new_runtime();s=SessionStore();start(c,r,s,[])
    t=r.active.start_ns
    c.at(t+r.period);q=r.begin(c(),1);assert q
    p=generate(s,q,[])
    c.at(t+10*r.period)
    with pytest.raises(RuntimeError,match='late response'): r.accept(q,p)
    assert r.pending is None and r.applied_until==1


def test_buffer_exhaustion_and_stale_observation():
    c,r=new_runtime();s=SessionStore();start(c,r,s,[])
    t=r.active.start_ns
    c.at(t+r.period);assert r.begin(c(),0) is None
    for j in range(1,10):
        c.at(t+j*r.period);r.tick(receipt(c),lambda p,t:True)
    c.at(t+10*r.period)
    with pytest.raises(RuntimeError,match='buffer exhausted'): r.tick(receipt(c),lambda p,t:True)


def test_checkpoint_contract(tmp_path):
    cfg=SimpleNamespace(rolling_policy_hz=50.,asset_id='robot',use_quantile_norm=True)
    with pytest.raises(ValueError):validate_checkpoint_contract(tmp_path,cfg)
    (tmp_path/'rolling_rtc_contract.json').write_text(json.dumps(checkpoint_contract(cfg)))
    validate_checkpoint_contract(tmp_path,cfg)
    cfg.rolling_policy_hz=45.
    with pytest.raises(ValueError):validate_checkpoint_contract(tmp_path,cfg)


def test_server_adapter():
    c,r=new_runtime();q=r.begin(c(),0);s=SessionStore()
    image=np.zeros((3,4,3),np.uint8)
    frame={'obs':{'state':np.zeros(62),'cam.head':image,'cam.hand_left':image,'cam.hand_right':image,'language':['test']},'rolling_rtc':q.to_dict(),'rolling_rtc_action_layout':LAYOUT,'ref_timestamp':1.,'loc_timestamp':2.}
    class P:
        def infer(self,inp):
            assert inp['observation/state'].shape==(62,) and inp['prompt']=='test'
            return generate(s,Request.from_dict(inp['rolling_rtc']),[])
    result=infer_rolling(P(),[frame])
    assert r.accept(q,{**result['ext']['rolling_rtc'],'actions':result['pred_action']})
    assert r.applied_until==0
    frame['rolling_rtc_action_layout']='wrong'
    with pytest.raises(ValueError):infer_rolling(P(),[frame])
    new=patch_server('class ModelVLA:\n    def infer(self, sequence):\n        return sequence\n')
    compile(new,'fixture','exec')
