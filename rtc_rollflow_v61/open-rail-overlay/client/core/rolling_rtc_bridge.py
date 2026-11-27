"""Narrow hooks into the existing VLAClient observation/inference/control threads.

V5 is opt-in. Hardware lacking a verified receipt/timestamp/stop interface is
rejected, never silently sent through the latest-wins control proxy.
"""
import time
import json
from threading import Lock
from pathlib import Path
import numpy as np
from .rolling_rtc_runtime import Runtime, Receipt
from .rolling_rtc_protocol import LAYOUT
from .rolling_rtc_recording import AlignedRecorder


class Bridge:
    def __init__(self, client, cfg):
        self.client=client
        self.robot=client.robot
        self.cfg=cfg
        self.last_language=None
        self.recorder=None
        self.layout=cfg.get('action_layout',LAYOUT)
        self.action_dim=cfg.get('action_dim',16)
        for method in ('rolling_rtc_apply','rolling_rtc_validate','rolling_rtc_stop','rolling_rtc_reset'):
            if not callable(getattr(self.robot,method,None)):
                raise RuntimeError(f'V5 disabled: robot driver must implement {method}; no enqueue-as-ACK fallback')
        if getattr(self.robot,'rolling_rtc_action_layout',None)!=self.layout:
            raise RuntimeError('robot driver must explicitly support configured model action layout')
        if client.config.vision.preprocess.method != 'none':
            raise ValueError('disable RAIL image resize/crop; OpenPI owns training-compatible crop')
        if client.config.vision.history_frame or client.config.language.auto_mode or client.config.record.switch:
            raise ValueError('V5 first release: single synchronized observation, manual instruction, legacy recorder off')
        self.runtime=Runtime(policy_hz=cfg['policy_hz'],mode=cfg.get('mode','async'),
             timing_tolerance_ms=cfg.get('timing_tolerance_ms',4.),
             install_margin_ms=cfg.get('install_margin_ms',5.),
             hold_max_age_ms=cfg.get('hold_max_age_ms',1000.),
             initial_lead_steps=cfg.get('initial_lead_steps',10),
             action_layout=self.layout,action_dim=self.action_dim,
             observation_tolerance_ms=cfg.get('observation_tolerance_ms'),
             max_observation_age_ms=cfg.get('max_observation_age_ms'))
        self.robot.rolling_rtc_reset(self.runtime.episode_id,self.runtime.epoch_ns,self.runtime.hz)
        self._stop_lock = Lock()
        self._stopped = False

    def guard(self):
        if self.client._teleop()._use_teleop_enabled():
            raise RuntimeError('teleop must be disabled in V5; use safe stop then reset')
        if self.client.config.vision.preprocess.method != 'none':
            raise RuntimeError('preprocessing changed while V5 active')
        if self.client.config.language.auto_mode or self.client.config.vision.history_frame or (self.client.config.record.switch and self.recorder is None):
            raise RuntimeError('configuration changed while V5 active')
        lang=self.client.task_language_manager.get_current_language()
        if self.last_language is not None and lang!=self.last_language:
            raise RuntimeError('instruction changed: stop and reset rolling episode')
        return lang

    def stop(self,reason,*,fault=True):
        self.client.is_control_thread_running=False
        self.client.is_inference_thread_running=False
        self.runtime.invalidate(reason)
        if fault and self.recorder is not None:
            self.recorder.invalidate(reason)
        with self._stop_lock:
            if not self._stopped:
                self.robot.rolling_rtc_stop(reason) # driver must cancel/hold safely; no new commands
                self._stopped=True
        if self.cfg.get('ledger_dir'):
            try:
                self.runtime.dump_ledger(Path(self.cfg['ledger_dir'])/(self.runtime.episode_id+'.json'))
            except Exception:
                self.client.logger.exception('ledger export failed')

    def reset(self):
        if self.recorder is not None: raise RuntimeError('stop recording before reset')
        self.stop('reset')
        self.runtime.reset()
        self.robot.rolling_rtc_reset(self.runtime.episode_id,self.runtime.epoch_ns,self.runtime.hz)
        self._stopped = False
        self.last_language=None

    def start_recording(self):
        """Opt-in exact pairs; use existing RAIL writer, never legacy latest-action queue."""
        with self.client._control_execution_lock:
            return self._start_recording_locked()

    def _start_recording_locked(self):
        c=self.client
        if not self.cfg.get('aligned_recording',False):
            raise RuntimeError('aligned_recording must be explicitly enabled and validated for this dataset')
        if self.recorder is not None or self.runtime.error or self.runtime.issued_until or self.runtime.active is not None:
            raise RuntimeError('start a new recording before the first policy command')
        mapper=getattr(self.robot,'rolling_rtc_dataset_pair',None)
        manager=c.data_record_manager
        if not callable(mapper) or not callable(getattr(manager,'add_rolling_pair',None)):
            raise RuntimeError('verified dataset codec and exact-pair recorder hook required')
        if not c.camera_shape_dict:
            raise RuntimeError('start observation and verify camera geometry first')
        # Require an explicit schema: no 16D commands written into a 48D raw dataset.
        dim=self.cfg.get('dataset_action_dim')
        if type(dim) is not int or dim<1 or not self.cfg.get('ledger_dir'):
            raise ValueError('dataset_action_dim and ledger_dir required')
        task_dir=manager.start_recording(task_id=c.config.language.task_id,
             sub_task_id=c.config.language.sub_task_id,camera_shape=c.camera_shape_dict)
        if not task_dir: raise RuntimeError('native writer did not start')
        session=manager._get_recording_session_id()
        def sink(frame,rec):
            observation,action,extra=mapper(frame,rec)
            action=np.asarray(action)
            if action.shape!=(dim,) or not np.isfinite(action).all(): raise ValueError('dataset action schema mismatch')
            if not isinstance(observation,dict) or not isinstance(observation.get('obs'),dict):
                raise ValueError('dataset codec must return RAIL observation mapping')
            if not isinstance(extra,dict): raise ValueError('dataset codec must return metadata mapping')
            info={**extra,'rolling_rtc':{'episode_id':rec.episode_id,'policy_step':rec.policy_step,
                  'capture_ns':frame['rolling_rtc_capture_ns'],'scheduled_ns':rec.scheduled_ns,
                  'issued_ns':rec.issued_ns,'applied_ns':rec.applied_ns,'plan_id':rec.plan_id}}
            manager.add_rolling_pair(observation,action,info,session)
        self.recorder=AlignedRecorder(self.runtime.episode_id,0,sink,tolerance_ns=self.runtime.obs_tol)
        c.config.record.switch=True
        return task_dir

    def record_observation(self,frame):
        recorder=self.recorder
        if recorder is not None: recorder.observation(frame)

    def stop_recording(self):
        if self.recorder is None: return None
        # Prevent a concurrent apply from racing the terminal step snapshot.
        c=self.client
        with c._control_execution_lock:
            recorder=self.recorder; self.recorder=None; c.config.record.switch=False
            end=self.runtime.applied_until
        report=recorder.close(end)
        report['native_dataset_verified']=False  # requires persisted Parquet/video audit
        try: c.data_record_manager.stop_recording()
        except Exception as exc:
            report['valid']=False; report['error']=str(exc)
            raise
        finally:
            path=Path(self.cfg['ledger_dir'])/(report['episode_id']+'.recording.json')
            path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(report,indent=2))
        return report

    def publish_visualization(self,rec):
        vis=getattr(self.client,'visualize_server',None)
        if vis is None: return
        measure=getattr(self.robot,'rolling_rtc_visual_state',None)
        state=None if not callable(measure) else np.asarray(measure(),dtype=np.float32).copy()
        if state is not None and (state.shape!=rec.action.shape or not np.isfinite(state).all()):
            raise ValueError('visualization state not in declared action layout')
        # No RDM get_action_fitted() here; visualization is a read-only tap.
        vis.update_chart_data(action_fitted=rec.action.copy(),action_raw=rec.action.copy(),
                              current_state=state,observe_period=1/self.runtime.hz,control_period=1/self.runtime.hz)

    def infer(self):
        try:
            return self._infer_once()
        except Exception as exc:
            self.client.is_control_thread_running=False
            self.client.is_inference_thread_running=False
            self.stop(str(exc))
            raise

    def _infer_once(self):
        c=self.client
        if not c.is_control_thread_running or not c.is_inference_thread_running or self.runtime.error:
            time.sleep(.002); return
        lang=self.guard()
        if self.runtime.pending is not None or self.runtime.inflight is not None:
            time.sleep(.001); return
        frame=c.realtime_data_manager.pop_observe_data(num_samples=1,latest_only=True)
        if frame is None:
            time.sleep(.001); return
        if frame.get('rolling_rtc_episode_id')!=self.runtime.episode_id:
            time.sleep(.001); return
        req=self.runtime.begin(frame['rolling_rtc_capture_ns'],frame['rolling_rtc_observation_step'])
        if req is None:
            time.sleep(.001); return
        self.last_language=lang
        frame={**frame,'obs':dict(frame['obs']),'rolling_rtc':req.to_dict(),'rolling_rtc_action_layout':self.layout}
        # The existing ZMQ inference thread owns this call and matches request_id.
        timeout=int(c.config.vla_zmq.infer_timeout)
        if req.parent_plan_id==0: timeout*=4
        timeout=min(timeout, int(self.runtime.request_timeout(req)*1000))
        if timeout<=0:
            self.runtime.invalidate("no inference time budget")
            raise RuntimeError("no inference time budget")
        result=c._request_inference(frame, timeout_ms=timeout)
        if self.runtime.error or not c.is_control_thread_running or not c.is_inference_thread_running:
            return
        data=None if result is None else result.get('data')
        payload=None
        if data is not None and data.get('type')=='vla_action':
            payload={**data.get('ext',{}).get('rolling_rtc',{}),'actions':data['pred_action']}
        self.guard()  # reject language/config changes while RPC was in flight
        if self.runtime.accept(req,payload):
            c.realtime_data_manager.add_infer_count()

    def control(self):
        c=self.client
        if not c.is_control_thread_running: return
        try:
            with c._control_execution_lock:
                if not c.is_control_thread_running: return
                self.guard()
                rec=self.runtime.tick(self.robot.rolling_rtc_apply,self.robot.rolling_rtc_validate)
                if rec is not None:
                    c._teleop()._set_last_executed_action(rec.action.copy())
                    if self.recorder is not None and not self.recorder.applied(rec):
                        raise RuntimeError(self.recorder.error or 'recording closed unexpectedly')
            if rec is not None:
                try: self.publish_visualization(rec)
                except Exception: c.logger.exception('rolling visualization failure (read-only tap)')
        except Exception as exc:
            c.is_control_thread_running=False
            c.is_inference_thread_running=False
            self.stop(str(exc))
            c.logger.exception('Rolling RTC stopped; explicit reset required')


def maybe_create(client):
    cfg=client.config.get('rolling_rtc',{})
    return Bridge(client,cfg) if cfg.get('enabled',False) else None
