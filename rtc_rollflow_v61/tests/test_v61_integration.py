"""Release hardening tests: actual transport, simulated actuator and hook contracts.
No fixture here is the upstream RAIL checkout or a hardware SDK.
"""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from threading import Thread, Event, RLock, Lock
from types import SimpleNamespace as NS
import ast
import dataclasses
import logging
import time
import numpy as np
import pytest
import torch

from test_v5 import ROOT, Clock, new_runtime, generate, start, receipt
from test_v52_clients import websocket, rail_wire, Oracle, Driver, META, obs
from openpi_client.rolling_rtc_protocol import C,H,K,LAYOUT,Request,SessionStore,observation_digest
from openpi_client.rolling_rtc_runtime import Runtime, Receipt, Record
from openpi_client.rolling_rtc_client import RollingClient
from openpi_client.rolling_rtc_codec import ActionCodec, CodecDriver
from openpi_client.rolling_rtc_recording import AlignedRecorder
from client.core.rolling_rtc_bridge import Bridge, maybe_create
from client.core.rolling_rtc_runtime import Runtime as RailRuntime, Receipt as RailReceipt
from client.core.rolling_rtc_codec import CodecDriver as RailCodecDriver
from server.models.openpi.rolling_rtc_adapter import infer_rolling
from install_open_rail import patch_recorder, patch_server, patch_server_core
from openpi.models_pytorch import rolling_rtc as roll


def make_codec(n=16, layout=LAYOUT):
    names=tuple('j'+str(i) for i in range(n))
    return ActionCodec(layout,'native',names,names[::-1],tuple((-2. if i%2 else .5) for i in range(n)),
                       tuple(.1*i for i in range(n)),(-1000.,)*n,(1000.,)*n)

@pytest.mark.parametrize('n',[3,7,16,32])
def test_named_codec_roundtrip(n):
    codec=make_codec(n);a=np.random.default_rng(n).uniform(-1,1,(10,n)).astype(np.float32)
    np.testing.assert_allclose(codec.decode(codec.encode(a)),a,rtol=0,atol=1e-7)
    with pytest.raises(ValueError):codec.encode(np.zeros(n+1))
    with pytest.raises(ValueError):codec.encode(np.full(n,10000.))
    with pytest.raises(ValueError):dataclasses.replace(codec,native_names=('same',)*n)
    with pytest.raises(ValueError):dataclasses.replace(codec,scale=(0.,)*n)


def test_codec_does_not_repair_receipt_or_clip():
    codec=make_codec(3,'three');clock=Clock()
    class Raw:
        rolling_rtc_action_layout='native'
        def rolling_rtc_apply(self,e,p,i,a,due):return Receipt(e,p,i+1,clock(),a+0.001,False)
    drv=CodecDriver(Raw(),codec)
    r=drv.rolling_rtc_apply('ep',1,0,np.ones(3),clock())
    assert r.policy_step==1 and not r.tracking_ok
    assert not np.allclose(r.applied_action,np.ones(3))


def test_generic_policy_contract_through_both_adapters():
    layout='three_absolute';dim=3;hz=20.
    class P:
        metadata={'rolling_rtc':{**META['rolling_rtc'],'policy_hz':hz,'action_layout':layout,'action_dim':dim}}
        def __init__(self):self.s=SessionStore(action_layout=layout,action_dim=dim)
        def rolling_rail_observation(self,o):return {'observation/state':o['state']}
        def infer(self,data):
            q=Request.from_dict(data['rolling_rtc']);a=np.repeat(np.arange(q.target_start_step,q.target_start_step+C)[:,None],dim,1).astype(np.float32)
            return self.s.transact(q,lambda prev:({'actions':a},np.zeros((H,32),np.float32)))
    p=P();clock=Clock();r=Runtime(policy_hz=hz,mode='sync',clock=clock,action_layout=layout,action_dim=dim)
    q=r.begin(clock(),0);frame={'obs':{'state':np.zeros(5)},'rolling_rtc':q.to_dict(),'rolling_rtc_action_layout':layout,'ref_timestamp':0,'loc_timestamp':0}
    out=infer_rolling(p,[frame]);assert r.accept(q,{**out['ext']['rolling_rtc'],'actions':out['pred_action']})
    class Driver3(Driver):rolling_rtc_action_layout=layout
    with websocket(p,p.metadata) as policy:
        drv=Driver3(clock,Receipt);client=RollingClient(policy,drv,policy_hz=hz,mode='sync',clock=clock,action_layout=layout,action_dim=dim)
        assert client.infer({'observation/state':np.zeros(5)},capture_ns=clock(),observation_step=0)
        assert client.tick().action.shape==(3,)
        client.stop('done')
        with pytest.raises(ValueError):RollingClient(policy,drv,policy_hz=hz,mode='sync',clock=clock,action_layout=layout,action_dim=4)


def test_capture_uses_acquisition_not_later_cursor_and_read_only_snapshot():
    c,r=new_runtime();s=SessionStore();start(c,r,s,[])
    t0=r.active.start_ns; c.at(t0+r.period-1_000_000);stamp=c();idx=r.observation_step_at(stamp);assert idx==1
    c.at(t0+r.period);r.tick(receipt(c),lambda *_:True)
    assert r.applied_until==2 and r.observation_step_at(stamp)==1 and r.completed_until()==1
    assert r.begin(stamp,2) is None and r.status()['observation_rejection']=='capture_cursor_mismatch'
    q=r.begin(stamp,1);assert q.delay==9 and q.applied_until==2
    assert r.status()['observation_phase_ns']==-1_000_000
    snap=r.snapshot();snap['active_actions'][:]=-99;snap['last_applied'][:]=-99
    assert r.applied_until==2 and r.records[-1].action[0]==1 and r.active.actions[1,0]==1
    r.invalidate('stop');c.at(c()+100_000_000);assert r.completed_until()==1


def test_valid_pre_action_frame_can_launch_just_before_lead_threshold():
    c,r=new_runtime();s=SessionStore();start(c,r,s,[])
    r.latencies.extend([25_000_000]*4);assert r.lead_steps==2
    t0=r.active.start_ns
    for i in range(1,8):
        c.at(t0+i*r.period);r.tick(receipt(c),lambda *_:True)
    c.at(t0+8*r.period-1_000_000)
    q=r.begin(c(),8);assert q.delay==2


def test_off_grid_capture_is_rejected_explicitly():
    c,r=new_runtime();s=SessionStore();start(c,r,s,[])
    c.at(r.active.start_ns+1_000_000)
    assert r.observation_step_at(c())==1
    assert r.begin(c(),1) is None and r.status()['observation_rejection']=='observation_phase_outside_contract'

@pytest.mark.parametrize('kind',['missing','nan','wrong_dim','wrong_layout'])
def test_bad_response_faults_without_advancing(kind):
    c,r=new_runtime();s=SessionStore();q=r.begin(c(),0);p=generate(s,q,[])
    if kind=='missing':del p['actions']
    elif kind=='nan':p['actions'][0,0]=np.nan
    elif kind=='wrong_dim':p['actions']=p['actions'][:,:2]
    else:p['action_layout']='bad'
    with pytest.raises(RuntimeError):r.accept(q,p)
    assert r.error and r.applied_until==0 and r.pending is None


def record(i,ep='ep'):
    t=100_000_000+i*20_000_000
    return Record(ep,1+i//10,i,t,t+1_000,t+2_000,np.full(16,i,np.float32))

def frame(i,ep='ep',shift=-1_000):
    return {'rolling_rtc_episode_id':ep,'rolling_rtc_observation_step':i,
            'rolling_rtc_capture_ns':record(i).scheduled_ns+shift,'image':np.full((2,2,3),i,np.uint8)}


def test_recorder_out_of_order_exact_pairs_and_no_mutable_frame_alias():
    pairs=[];r=AlignedRecorder('ep',0,lambda f,a:pairs.append((f,a)),tolerance_ns=4_000_000,capacity=64)
    for i in range(20):
        f=frame(i)
        if i%2:assert r.applied(record(i));assert r.observation(f)
        else:assert r.observation(f);assert r.applied(record(i))
        f['image'][:]=255
    report=r.close(20);assert report['valid'] and report['pairs']==20
    assert [a.policy_step for _,a in pairs]==list(range(20))
    for f,a in pairs:assert f['image'][0,0,0]==a.policy_step==a.action[0]

@pytest.mark.parametrize('case',['missing','post_action','stale','wrong_epoch','duplicate_receipt'])
def test_recorder_never_invents_missing_pairs(case):
    r=AlignedRecorder('ep',0,lambda f,a:None,tolerance_ns=4_000_000)
    if case=='missing':r.applied(record(0))
    elif case=='post_action':r.observation(frame(0,shift=20_000));r.applied(record(0))
    elif case=='stale':r.observation(frame(0,shift=-10_000_000));r.applied(record(0))
    elif case=='wrong_epoch':r.observation(frame(0,ep='old'));r.applied(record(0))
    else:r.observation(frame(0));r.applied(record(0));r.applied(record(0))
    assert not r.close(1)['valid']


def test_recorder_can_wait_for_correct_pre_action_capture_after_stale_cold_frame():
    pairs=[];r=AlignedRecorder('ep',0,lambda f,a:pairs.append(f),tolerance_ns=4_000_000)
    r.observation(frame(0,shift=-40_000_000));r.applied(record(0));r.observation(frame(0))
    assert r.close(1)['valid'];assert pairs[0]['rolling_rtc_capture_ns']==frame(0)['rolling_rtc_capture_ns']


def test_legacy_recorder_hook_preserves_original_method_and_exact_pair_queue():
    # Minimal interface fixture, NOT upstream file.
    from queue import Queue
    source='''class DataRecordManager:
    def _get_recording_session_id(self): return self.session
    def original(self): return self.shared_data.running.is_set()
    def read(self):
        step_state, step_action, step_extra, step_teleop = self.record_queue.get(timeout=1)
        return step_state, step_action, step_extra, step_teleop
'''
    new=patch_recorder(source);ns={};exec(new,ns);m=ns['DataRecordManager']();m.session=4;m.shared_data=NS(running=Event());m.shared_data.running.set();m.record_queue=Queue()
    m.add_rolling_pair({'obs':{}},np.arange(3),{'step':7},4);o,a,e,t=m.read()
    assert e=={'step':7} and t is None and m.original();np.testing.assert_array_equal(a,np.arange(3))
    with pytest.raises(RuntimeError):m.add_rolling_pair({},np.zeros(3),{},3)
    with pytest.raises(ValueError):patch_recorder(source.replace('step_teleop =','changed ='))
    assert maybe_create(NS(config={})) is None  # legacy path does not require new driver


def test_websocket_timeout_then_explicit_reset_reconnects_new_episode():
    class Slow(Oracle):
        def __init__(self):super().__init__();self.first=True
        def infer(self,data):
            if self.first:self.first=False;time.sleep(.06)
            return super().infer(data)
    oracle=Slow()
    with websocket(oracle) as policy:
        q=Request('old','old:0',0,0,0,0,0,(False,)*10,50.)
        with pytest.raises(TimeoutError):policy.infer({**obs(0),'rolling_rtc':q.to_dict()},timeout=.005)
        assert policy._ws.state.name=='CLOSED'
        policy.reset()
        q=Request('new','new:0',0,0,0,0,0,(False,)*10,50.)
        out=policy.infer({**obs(0),'rolling_rtc':q.to_dict()},timeout=1.)
        assert out['roll/episode_id']=='new' and out['roll/plan_id']==1


class FeedbackOracle:
    """Real Torch sampler, ideal known field with measurement-dependent target."""
    def __init__(self):self.s=SessionStore();self.requests=[];self.rng=np.random.default_rng(7)
    def infer(self,data):
        d=dict(data);q=Request.from_dict(d.pop('rolling_rtc'));measured=float(d['observation/state'][0]);self.requests.append((q,measured))
        time.sleep(float(self.rng.uniform(.010,.025))) # real loopback jitter
        def gen(prev):
            k=q.target_start_step
            correction=float(np.clip(.1*(.003*q.observation_step-measured),-.0004,.0004))
            target=torch.zeros(1,H,32);target[:,:,:16]=torch.arange(k-C+1,k+41,dtype=torch.float32)[None,:,None]*.003+correction
            old=None if prev is None else torch.from_numpy(prev)[None]
            a,z=roll.update(lambda z,t:torch.where(t[...,None]>0,(z-target)/t[...,None].clamp_min(1e-6),0.),torch.zeros(1,H if old is None else C,32),prev_latent=old)
            return {'actions':a[0,:,:16].numpy()},z[0].numpy()
        return self.s.transact(q,gen,observation_digest=observation_digest(d))


class Actuator:
    """Numerical first-order command-tracking plant, not a hardware adapter."""
    rolling_rtc_action_layout='native'
    def __init__(self,codec,receipt_cls):self.codec=codec;self.receipt_cls=receipt_cls;self.lock=Lock();self.stops=[]
    def rolling_rtc_reset(self,*_):self.q=np.zeros(16,np.float32);self.commands=[];self.errors=[]
    def rolling_rtc_stop(self,reason):self.stops.append(reason)
    def rolling_rtc_validate(self,p,ts):return np.isfinite(p.actions).all() and np.max(np.abs(self.codec.decode(p.actions)))<1.
    def rolling_rtc_apply(self,e,p,i,a,due):
        with self.lock:
            cmd=self.codec.decode(a);self.q+=.45*(cmd-self.q);err=float(np.max(np.abs(self.q-cmd)));self.commands.append((i,cmd.copy(),self.q.copy()));self.errors.append(err)
            return self.receipt_cls(e,p,i,time.monotonic_ns(),a.copy(),bool(err<.02))
    def observation(self):
        with self.lock:
            x=obs(0);x['observation/state'][:16]=self.q;return x


def rail_frame(x,r,stamp,i):
    return {'obs':{'state':x['observation/state'],'cam.head':x['observation/images/head_camera'],
                   'cam.hand_left':x['observation/images/left_color'],'cam.hand_right':x['observation/images/right_color'],'language':[x['prompt']]},
            'ref_timestamp':stamp/1e9,'loc_timestamp':stamp/1e9,'rolling_rtc_episode_id':r.episode_id,
            'rolling_rtc_capture_ns':stamp,'rolling_rtc_observation_step':i}


def rail_client(driver,request,mode,*,hz=20.,cfg_extra=None):
    teleop=NS(_use_teleop_enabled=lambda:False,_set_last_executed_action=lambda a:None)
    manager=NS(frame=None,add_infer_count=lambda:None)
    manager.pop_observe_data=lambda **kw:manager.frame
    cfg=NS(vision=NS(preprocess=NS(method='none'),history_frame=False),language=NS(auto_mode=False,task_id='test',sub_task_id=0),record=NS(switch=False),vla_zmq=NS(infer_timeout=1000))
    c=NS(robot=driver,config=cfg,realtime_data_manager=manager,_teleop=lambda:teleop,task_language_manager=NS(get_current_language=lambda:'test'),is_control_thread_running=True,is_inference_thread_running=True,_control_execution_lock=RLock(),_request_inference=request,logger=logging.getLogger('v61'),camera_shape_dict={'cam.head':(4,8,3)})
    b=Bridge(c,{'policy_hz':hz,'mode':mode,'timing_tolerance_ms':10.,'observation_tolerance_ms':10.,'max_observation_age_ms':50.,**(cfg_extra or {})})
    return c,b


def run_wallclock(r,driver,launch,tick,stop,mode,steps=40):
    """Real wall clock, independent control thread, pre-action acquisition."""
    done=Event();errors=[];seen=set()
    def control():
        try:
            while not done.is_set():
                if r.applied_until>=steps:return
                tick();time.sleep(.001)
        except Exception as e:errors.append(e);done.set()
    t=Thread(target=control,daemon=True);t.start();limit=time.monotonic()+8
    try:
        while r.applied_until<steps and not done.is_set() and time.monotonic()<limit:
            if r.error:raise RuntimeError(r.error)
            with r._lock: # atomic simulator sample; physical hardware needs synchronized SDK timestamps
                stamp=r.clock();i=r.observation_step_at(stamp);active=r.active
                ready=r.pending is None and r.inflight is None
                if active is None:can=ready
                elif active.end>=steps:can=False
                elif mode=='sync':can=ready and r.applied_until==active.end and stamp>=r.boundary_ns()
                else:
                    due=active.start_ns+(i-active.start)*r.period
                    can=ready and i>=active.end-r.lead_steps and i<active.end and due-5_000_000<=stamp<=due+1_000_000
                x=driver.observation() if can else None
            if x is not None and (active.plan_id if active else 0,i) not in seen:
                seen.add((active.plan_id if active else 0,i));launch(x,stamp,i)
            else:time.sleep(.0008)
        assert not errors,errors
        assert r.applied_until==r.issued_until==steps and r.error is None, r.status()
        assert [i for i,_,_ in driver.commands]==list(range(steps))
        values=np.array([a[0] for _,a,_ in driver.commands]);assert np.all(np.diff(values)>0),values
        assert max(driver.errors)<.02
        jitter=max((rec.applied_ns-rec.scheduled_ns)/1e6 for rec in r.records)
        assert jitter<=r.tol/1e6
        print(f'{mode}: {steps} actual-time simulated applications; max tracking error {max(driver.errors):.6f}; max apply jitter {jitter:.3f}ms')
    finally:
        done.set();t.join(2);stop('complete');assert not t.is_alive()

@pytest.mark.parametrize('transport',['ws','zmq'])
@pytest.mark.parametrize('mode',['sync','async'])
def test_real_clock_feedback_closed_loop(transport,mode):
    oracle=FeedbackOracle();codec=make_codec();hz=20.
    if transport=='ws':
        native=Actuator(codec,Receipt);driver=CodecDriver(native,codec)
        with websocket(oracle,{'rolling_rtc':{**META['rolling_rtc'],'policy_hz':hz}}) as policy:
            c=RollingClient(policy,driver,policy_hz=hz,mode=mode,timing_tolerance_ms=10.,observation_tolerance_ms=10.,max_observation_age_ms=50.)
            run_wallclock(c.runtime,native,lambda x,ts,i:c.infer(x,capture_ns=ts,observation_step=i),c.tick,c.stop,mode)
    else:
        native=Actuator(codec,RailReceipt);driver=RailCodecDriver(native,codec)
        with rail_wire(oracle) as request:
            c,b=rail_client(driver,request,mode)
            def launch(x,ts,i):c.realtime_data_manager.frame=rail_frame(x,b.runtime,ts,i);b.infer()
            run_wallclock(b.runtime,native,launch,b.control,b.stop,mode)
    assert len(oracle.requests)==4
    assert oracle.requests[0][1]==0 and oracle.requests[-1][1]>0 # actual feedback observed
    if mode=='async':assert any(q.delay>0 for q,_ in oracle.requests[1:])
    else:assert all(q.delay==0 for q,_ in oracle.requests)


def test_rail_exact_pair_writer_and_visualization_hook(tmp_path):
    # Model/SDK/writer mocks, actual production Bridge/Runtime/recorder.
    clock=Clock();driver=Driver(clock,RailReceipt)
    oracle=Oracle()
    def request(f,timeout_ms):return {'data':infer_rolling(oracle,[f])}
    c,b=rail_client(driver,request,'sync',hz=50.,cfg_extra={'timing_tolerance_ms':4.,'observation_tolerance_ms':4.,'aligned_recording':True,'dataset_action_dim':16,'ledger_dir':str(tmp_path)})
    b.runtime=RailRuntime(policy_hz=50,mode='sync',clock=clock)
    pairs=[];charts=[]
    c.data_record_manager=NS(start_recording=lambda **kw:'task_dir',_get_recording_session_id=lambda:5,add_rolling_pair=lambda o,a,e,s:pairs.append((o,a.copy(),e,s)),stop_recording=lambda:None)
    driver.rolling_rtc_dataset_pair=lambda f,r:({'obs':{'state':f['obs']['state'].copy()}},r.action.copy(),{})
    driver.rolling_rtc_visual_state=lambda:np.zeros(16)
    c.visualize_server=NS(update_chart_data=lambda **kw:charts.append(kw))
    assert b.start_recording()=='task_dir'
    for i in range(20):
        if i==0:ts=clock()
        elif i==10:ts=b.runtime.boundary_ns();clock.at(ts)
        else:ts=b.runtime.active.start_ns+(i-b.runtime.active.start)*b.runtime.period;clock.at(ts)
        f=rail_frame(obs(i),b.runtime,ts,i);b.record_observation(f)
        if i%10==0:c.realtime_data_manager.frame=f;b.infer()
        b.control()
        # Fake clock advances instantly; allow the actual bounded writer worker
        # to drain, as it would between real 50 Hz policy nodes.
        deadline=time.monotonic()+1
        while len(pairs)<i+1 and time.monotonic()<deadline and not b.recorder.error:
            time.sleep(.001)
        assert len(pairs)==i+1, b.recorder.error
    report=b.stop_recording();assert report['valid'] and report['pairs']==20 and not report['native_dataset_verified']
    assert len(pairs)==len(charts)==20 and b.runtime.applied_until==20
    for i,(o,a,e,s) in enumerate(pairs):assert o['obs']['state'][0]==a[0]==e['rolling_rtc']['policy_step']==i and s==5
    charts[0]['action_raw'][:]=-999;assert b.runtime.records[0].action[0]==0
    b.stop('complete',fault=False)

@pytest.mark.parametrize('raw_dim',[48,62])
@pytest.mark.parametrize('quantile',[False,True])
def test_actual_teleavatar_transform_train_infer_roundtrip(raw_dim,quantile):
    # Exact production transform definitions, isolated from unavailable
    # Flax/LeRobot imports. Do not call this full dataset integration.
    import einops
    from test_v6_torch import definitions,SRC
    from openpi_client.rolling_rtc_protocol import sample_training_window
    delays=iter(range(11))
    scope=definitions(SRC/'policies/teleavatar_v2_policy.py',
        {'_parse_image','_extract_stereo_view','_gripper_effort_to_trigger','_gripper_trigger_to_effort','_state_14d','TeleavatarInputs','TeleavatarOutputs'},
        dict(dataclasses=dataclasses,np=np,einops=einops,logger=logging.getLogger('transform-test'),
             transforms=NS(DataTransformFn=object),_model=NS(ModelType=str),
             sample_training_window=lambda x,m,delay=None:sample_training_window(x,m,delay=next(delays))))
    tf=definitions(SRC/'transforms.py',{'Normalize','Unnormalize','PadStatesAndActions','pad_to_dim'},
        dict(dataclasses=dataclasses,np=np,DataTransformFn=object,at=NS(PyTree=dict),NormStats=dict,DataDict=dict))
    stats=NS(mean=np.linspace(-.2,.2,16),std=np.linspace(.5,1,16),q01=np.full(16,-2.),q99=np.full(16,2.))
    norm=tf['Normalize'](None,quantile);un=tf['Unnormalize'](None,quantile)
    encode=norm._normalize_quantile if quantile else norm._normalize
    decode=un._unnormalize_quantile if quantile else un._unnormalize
    raw=np.random.default_rng(raw_dim).uniform(-1,1,(60,raw_dim)).astype(np.float32)
    raw[:,39]=np.linspace(-1.6,2.,60);raw[:,47]=raw[::-1,39]
    state=np.arange(raw_dim,dtype=np.float32)/100
    image=np.arange(4*8*3,dtype=np.uint8).reshape(4,8,3)
    train={'observation/state':state,'action':raw,'action_is_pad':np.arange(60)<2,'prompt':'pick'}
    infer={'observation/state':state,'prompt':'pick'}
    for key in ('left_color','right_color','head_camera'):
        infer['observation/images/'+key]=image.copy()
        train['observation/images/'+key]=image.transpose(2,0,1).astype(np.float32)/255
    a=scope['TeleavatarInputs']('pi05',rolling_prefix_steps=10);b=scope['TeleavatarInputs']('pi05')
    o=b(infer)
    for d in range(11):
        t=a(train);assert t['rolling_delay']==d
        assert np.array_equal(t['state'],o['state'])
        for k in o['image']:np.testing.assert_array_equal(t['image'][k],o['image'][k])
        # Use the exact source padding and inverse output transform.
        pad=tf['PadStatesAndActions'](32)
        z=pad({'state':t['state'].copy(),'actions':encode(t['actions'],stats)})
        assert z['actions'].shape==(50,32) and np.all(z['actions'][:,16:]==0)
        actual=scope['TeleavatarOutputs']()({'state':t['state'],'actions':decode(z['actions'],stats)})['actions']
        expected=raw[d:d+50][:,[*range(7),39,*range(8,15),47]]
        np.testing.assert_allclose(actual,expected,atol=3e-7,rtol=1e-6)
        np.testing.assert_array_equal(t['action_history_valid'],~train['action_is_pad'][d:d+50])
