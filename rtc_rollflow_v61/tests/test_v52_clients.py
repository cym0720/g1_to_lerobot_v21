"""Real local transports + production adapters; deterministic fake model/driver.
RAIL ROUTER/DEALER harness uses its pickle + JSON framing on loopback only.
It is NOT a checkout-wide VLAClient/VLAServer or hardware test.
"""
import asyncio
from contextlib import contextmanager
import json
import logging
import pickle
from pathlib import Path
from queue import Queue
from threading import Event, Thread, RLock
from types import SimpleNamespace as NS
import numpy as np
import pytest
import websockets.asyncio.server as ws_server
import zmq
import cv2
import jax
import jax.numpy as jnp

from test_v5 import Clock, ROOT
from openpi.models import rolling_instant as roll
from openpi_client.rolling_rtc_protocol import H,C,LAYOUT,VERSION,Request,SessionStore,observation_digest
from openpi_client.rolling_rtc_runtime import Receipt, Runtime
from openpi_client.rolling_rtc_client import RollingClient
from openpi_client.websocket_client_policy import WebsocketClientPolicy
from openpi.serving.websocket_policy_server import WebsocketPolicyServer
from client.core.rolling_rtc_bridge import Bridge
from client.core.rolling_rtc_runtime import Receipt as RailReceipt
from server.models.openpi.rolling_rtc_adapter import infer_rolling

META={'rolling_rtc': {'version':VERSION,'horizon':H,'chunk_size':C,'policy_hz':50.,'action_layout':LAYOUT}}


def obs(i):
    im=(np.arange(4*8*3,dtype=np.uint16).reshape(4,8,3)+i).astype(np.uint8)
    return {'observation/state':np.full(62,i,np.float32),'prompt':'test',
            **{'observation/images/'+k:im.copy() for k in ('head_camera','left_color','right_color')}}


class Oracle:
    """Fake policy. Cache stores index-valued actions to detect shift errors."""
    def __init__(self): self.sessions=SessionStore();self.requests=[]
    def infer(self, data):
        inp=dict(data);q=Request.from_dict(inp.pop('rolling_rtc'))
        assert inp['observation/state'][0]==q.observation_step
        for key,value in obs(q.observation_step).items():
            if key.startswith('observation/images/'):
                np.testing.assert_array_equal(inp[key],value)
        def gen(prev):
            k=q.target_start_step
            if prev is not None: np.testing.assert_array_equal(prev[10:20,0],np.arange(k-10,k))
            self.requests.append(q)
            a=np.repeat(np.arange(k,k+C,dtype=np.float32)[:,None],16,axis=1)
            z=np.repeat(np.arange(k-C,k+H-C,dtype=np.float32)[:,None],32,axis=1)
            return {'actions':a},z
        return self.sessions.transact(q,gen,observation_digest=observation_digest(inp))


class Driver:
    rolling_rtc_action_layout=LAYOUT
    def __init__(self, clock, receipt_cls): self.clock=clock;self.receipt_cls=receipt_cls;self.stops=[]
    def rolling_rtc_reset(self,*args): self.applied=[]
    def rolling_rtc_stop(self,reason): self.stops.append(reason)
    def rolling_rtc_validate(self,p,ts): return True # simulator only
    def rolling_rtc_apply(self,e,p,i,a,due):
        self.applied.append((i,a.copy()))
        return self.receipt_cls(e,p,i,self.clock(),a.copy(),True)


@contextmanager
def websocket(oracle,metadata=META):
    ready=Queue();stop=Event();errors=[]
    server=WebsocketPolicyServer(oracle,host='127.0.0.1',port=0,metadata=metadata)
    async def main():
        async with ws_server.serve(server._handler,'127.0.0.1',0,compression=None,max_size=None) as s:
            ready.put(s.sockets[0].getsockname()[1])
            await asyncio.to_thread(stop.wait)
    def run():
        try: asyncio.run(main())
        except BaseException as e: errors.append(e);ready.put(e)
    t=Thread(target=run,daemon=True);t.start()
    port=ready.get(timeout=5)
    if isinstance(port,BaseException): raise port
    policy=WebsocketClientPolicy('127.0.0.1',port)
    try: yield policy
    finally:
        policy._ws.close();stop.set();t.join(5)
        assert not t.is_alive() and not errors


@contextmanager
def rail_wire(oracle):
    # Trusted loopback test: never unpickle remote/untrusted data.
    ctx=zmq.Context();ready=Queue();stop=Event();errors=[]
    def serve():
        sock=ctx.socket(zmq.ROUTER);sock.linger=0
        try:
            port=sock.bind_to_random_port('tcp://127.0.0.1');ready.put(port)
            while not stop.is_set():
                if not sock.poll(50):continue
                ident,payload,meta=sock.recv_multipart()
                frame=pickle.loads(payload)
                # Same BGR->RGB decode semantics as RAIL VLAServer.
                for key,value in frame['obs'].items():
                    if key.startswith('cam.'):
                        frame['obs'][key]=cv2.imdecode(np.frombuffer(value,np.uint8),cv2.IMREAD_COLOR)[:,:,::-1]
                result=infer_rolling(oracle,[frame])
                sock.send_multipart([ident,pickle.dumps(result),meta])
        except BaseException as e: errors.append(e);ready.put(e)
        finally:sock.close()
    t=Thread(target=serve,daemon=True);t.start();port=ready.get(timeout=5)
    if isinstance(port,BaseException):raise port
    sock=ctx.socket(zmq.DEALER);sock.linger=0;sock.connect(f'tcp://127.0.0.1:{port}')
    def request(frame,timeout_ms):
        frame={**frame,'obs':dict(frame['obs'])}
        for key,value in frame['obs'].items():
            if key.startswith('cam.'):
                ok,encoded=cv2.imencode('.png',value[:,:,::-1]);assert ok
                frame['obs'][key]=encoded.tobytes()
        sock.send_multipart([pickle.dumps(frame),json.dumps({'request_id':frame['rolling_rtc']['request_id']}).encode()])
        if not sock.poll(timeout_ms): return None
        payload,meta=sock.recv_multipart();return {'data':pickle.loads(payload),'meta':json.loads(meta)}
    try: yield request
    finally:
        sock.close();stop.set();t.join(5);ctx.term();assert not t.is_alive() and not errors


def drive(runtime,clock,launch,tick,mode,blocks=20):
    assert launch(0);tick()
    rng=np.random.default_rng(47)
    for b in range(blocks):
        t0=runtime.active.start_ns; k=runtime.active.end
        lead=min(9,runtime.lead_steps); i=10-lead
        for j in range(1,10):
            clock.at(t0+j*runtime.period)
            if mode=='async' and b<blocks-1 and j==i:
                assert launch(k-10+j)
                # RPC has returned; still before issuing current node.
            tick()
        if b==blocks-1:break
        clock.at(t0+10*runtime.period)
        if mode=='sync': assert launch(k)
        tick()
    assert runtime.error is None
    assert runtime.applied_until==runtime.issued_until==blocks*10
    assert [r.policy_step for r in runtime.records]==list(range(blocks*10))
    np.testing.assert_array_equal([r.action[0] for r in runtime.records],np.arange(blocks*10))


@pytest.mark.parametrize('mode',['sync','async'])
def test_real_websocket_native_client(mode, oracle_cls=Oracle):
    oracle=oracle_cls();clock=Clock();driver=Driver(clock,Receipt)
    with websocket(oracle) as policy:
        with pytest.raises(RuntimeError,match='legacy brokers'): policy.infer(obs(0))
        client=RollingClient(policy,driver,policy_hz=50,mode=mode,clock=clock)
        drive(client.runtime,clock,lambda i:client.infer(obs(i),capture_ns=clock(),observation_step=i),client.tick,mode)
        assert len(oracle.requests)==20 and not driver.stops
        client.stop('test complete');assert driver.stops==['test complete']


@pytest.mark.parametrize('mode',['sync','async'])
def test_real_zmq_rail_bridge(mode, oracle_cls=Oracle):
    oracle=oracle_cls();clock=Clock();driver=Driver(clock,RailReceipt)
    with rail_wire(oracle) as request:
        teleop=NS(_use_teleop_enabled=lambda:False,_set_last_executed_action=lambda a:None)
        manager=NS(frame=None,add_infer_count=lambda:None)
        manager.pop_observe_data=lambda **kw:manager.frame
        cfg=NS(vision=NS(preprocess=NS(method='none'),history_frame=False),language=NS(auto_mode=False),record=NS(switch=False),vla_zmq=NS(infer_timeout=1000))
        client=NS(robot=driver,config=cfg,realtime_data_manager=manager,_teleop=lambda:teleop,task_language_manager=NS(get_current_language=lambda:'test'),is_control_thread_running=True,is_inference_thread_running=True,_control_execution_lock=RLock(),_request_inference=request,logger=logging.getLogger('test'))
        bridge=Bridge(client,{'policy_hz':50.,'mode':mode})
        # Bridge is unchanged production code; replace the time source only for deterministic tests.
        # The RAIL module's identical Receipt class is local to that vendored module.
        from client.core.rolling_rtc_runtime import Runtime as RailRuntime
        bridge.runtime=RailRuntime(policy_hz=50,mode=mode,clock=clock)
        def launch(i):
            x=obs(i);manager.frame={'obs':{'state':x['observation/state'],'cam.head':x['observation/images/head_camera'],'cam.hand_left':x['observation/images/left_color'],'cam.hand_right':x['observation/images/right_color'],'language':['test']},'ref_timestamp':0.,'loc_timestamp':0.,'rolling_rtc_episode_id':bridge.runtime.episode_id,'rolling_rtc_capture_ns':clock(),'rolling_rtc_observation_step':i}
            bridge.infer();return bridge.runtime.pending is not None
        drive(bridge.runtime,clock,launch,bridge.control,mode)
        assert len(oracle.requests)==20 and not driver.stops
        bridge.stop('test complete');assert driver.stops==['test complete']


def test_retry_payload_bound_and_layout():
    p=Oracle();q=Request('ep','id',0,0,0,0,0,(False,)*10,50.)
    a={**obs(0),'rolling_rtc':q.to_dict()};out=p.infer(a)
    assert out['action_layout']==LAYOUT
    np.testing.assert_array_equal(p.infer(a)['actions'],out['actions'])
    b={**a,'prompt':'changed'}
    with pytest.raises(ValueError,match='changed metadata or observation'):p.infer(b)
    assert len(p.requests)==1


def test_identical_shared_runtime():
    for name in ('rolling_rtc_protocol.py','rolling_rtc_runtime.py'):
        assert (ROOT/'openpi/packages/openpi-client/src/openpi_client'/name).read_bytes()==(ROOT/'open-rail-overlay/client/core'/name).read_bytes()


@pytest.mark.parametrize('g',roll.GROUP_COUNTS)
def test_all_group_divisors(g):
    key=jax.random.key(21);t=np.asarray(roll.grouped_times(key,batch_size=3,groups=g));assert t.shape==(3,40)
    assert np.all(np.diff(t,axis=1)>=0) and np.all((t>=.001)&(t<=1))
    for part in np.split(t,g,axis=1):np.testing.assert_array_equal(part,np.repeat(part[:,:1],part.shape[1],axis=1))
    if g==1:
        native=np.asarray(jax.random.beta(key,1.5,1,(3,))*.999+.001)
        np.testing.assert_array_equal(t[:,0],native)


def test_legacy_websocket_without_rolling_unchanged():
    class Legacy:
        def infer(self, data):return {'actions':np.zeros((30,16),np.float32)}
    with websocket(Legacy(), metadata={}) as policy:
        assert policy.infer(obs(0))['actions'].shape==(30,16)


def test_websocket_inflight_does_not_block_controller():
    entered, release = Event(), Event()
    class SlowOracle(Oracle):
        def infer(self,data):
            if data['rolling_rtc']['parent_plan_id']:
                entered.set()
                if not release.wait(2):raise TimeoutError('test gate')
            return super().infer(data)
    clock=Clock();driver=Driver(clock,Receipt)
    with websocket(SlowOracle()) as policy:
        client=RollingClient(policy,driver,policy_hz=50,mode='async',clock=clock)
        assert client.infer(obs(0),capture_ns=clock(),observation_step=0);client.tick()
        start=client.runtime.active.start_ns;clock.at(start+client.runtime.period)
        errors=[];result=[]
        def infer():
            try:result.append(client.infer(obs(1),capture_ns=clock(),observation_step=1))
            except BaseException as e:errors.append(e)
        t=Thread(target=infer,daemon=True);t.start()
        try:
            assert entered.wait(1)
            for j in range(1,5):
                clock.at(start+j*client.runtime.period);client.tick()
            assert client.runtime.applied_until==5 and client.runtime.pending is None
        finally:release.set();t.join(2)
        assert not t.is_alive() and not errors and result==[True]
        for j in range(5,11):clock.at(start+j*client.runtime.period);client.tick()
        assert client.runtime.active.start==10 and client.runtime.applied_until==11
