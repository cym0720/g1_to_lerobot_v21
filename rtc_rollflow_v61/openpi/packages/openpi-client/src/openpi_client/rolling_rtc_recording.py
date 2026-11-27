"""Policy-step keyed recording. No latest-action pairing, no disk I/O in tick.

Input frames are actual pre-action acquisitions. Receipt events contain the
actual applied command. A missing pair invalidates the recording, never fills
it with a repeated frame or predicted command.
"""
from copy import deepcopy
from queue import Queue, Full
from threading import Thread, Lock


class AlignedRecorder:
    def __init__(self, episode_id, start_step, sink, *, tolerance_ns, capacity=32):
        if capacity<2 or tolerance_ns<=0: raise ValueError('invalid recorder bounds')
        self.episode_id=episode_id; self.start_step=start_step; self.next_step=start_step
        self.sink=sink; self.tolerance_ns=tolerance_ns; self.capacity=capacity
        self._queue=Queue(maxsize=capacity); self._frames={}; self._receipts={}
        self._lock=Lock(); self.error=None; self.closed=False
        self._thread=Thread(target=self._run,daemon=True,name='rolling-aligned-recorder'); self._thread.start()

    def invalidate(self,reason):
        with self._lock:
            if self.error is None: self.error=str(reason)

    def _offer(self,kind,value):
        with self._lock:
            if self.closed or self.error is not None: return False
            try: self._queue.put_nowait((kind,value)); return True
            except Full: self.error='aligned recorder backlog overflow'; return False

    def observation(self,frame):
        # Copy on observation thread, not controller tick. The image buffer may
        # be reused by the sensor producer immediately after this call.
        return self._offer('frame',deepcopy(frame))

    def applied(self,record): return self._offer('receipt',record)

    def _run(self):
        while True:
            kind,value=self._queue.get()
            if kind=='stop': return
            if self.error is not None: continue
            try:
                if kind=='frame':
                    if value['rolling_rtc_episode_id']!=self.episode_id: continue
                    step=value['rolling_rtc_observation_step']
                    stamp=value['rolling_rtc_capture_ns']
                    if type(step) is not int or type(stamp) is not int: raise ValueError('invalid recording observation indices')
                    if step<self.next_step: continue
                    old=self._frames.get(step)
                    if old is None or stamp>old['rolling_rtc_capture_ns']: self._frames[step]=value
                else:
                    if value.episode_id!=self.episode_id: raise ValueError('recording receipt epoch mismatch')
                    step=value.policy_step
                    if step<self.next_step or step in self._receipts: raise ValueError('duplicate applied receipt')
                    self._receipts[step]=value
                while self.next_step in self._frames and self.next_step in self._receipts:
                    i=self.next_step; frame=self._frames.pop(i); rec=self._receipts[i]
                    capture=frame['rolling_rtc_capture_ns']
                    if capture>rec.issued_ns or abs(capture-rec.scheduled_ns)>self.tolerance_ns:
                        # A stale capture (e.g. during cold inference hold) can
                        # arrive before the later correct pre-action frame. Wait
                        # for a valid matching sample; never pair the stale one.
                        break
                    self._receipts.pop(i)
                    self.sink(frame,rec)
                    self.next_step+=1
                if len(self._frames)+len(self._receipts)>self.capacity or step-self.next_step>=self.capacity:
                    raise ValueError(f'unpaired policy step {self.next_step}')
            except Exception as exc: self.invalidate(exc)

    def close(self,expected_end,timeout=5.):
        with self._lock:
            if self.closed: raise RuntimeError('recording already closed')
            self.closed=True
        try: self._queue.put(('stop',None),timeout=timeout)
        except Full: self.invalidate('recorder close queue timeout')
        self._thread.join(timeout)
        if self._thread.is_alive(): self.invalidate('recorder worker did not stop')
        if self.next_step!=expected_end: self.invalidate(f'expected {expected_end}, paired through {self.next_step}')
        if expected_end<=self.start_step: self.invalidate('empty recording')
        return {'episode_id':self.episode_id,'start_step':self.start_step,'expected_end':expected_end,
                'paired_until':self.next_step,'pairs':self.next_step-self.start_step,'valid':self.error is None,'error':self.error}
