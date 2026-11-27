#!/usr/bin/env python3
"""Apply opt-in V5 hooks to a local clone of CMCC-TAO/open-rail.

All anchors and syntax checked before writing; backups and diff saved. Not a
replacement RAIL distribution. Fails if upstream interfaces have changed.
"""
import argparse
import ast
import difflib
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parent


def one(s,old,new):
    if s.count(old)!=1:
        raise ValueError(f'expected one exact source anchor: {old[:160]!r}')
    return s.replace(old,new,1)


def add_method(s, cls, name, code, *, at_end=False):
    t=ast.parse(s)
    classes=[n for n in t.body if isinstance(n,ast.ClassDef) and n.name==cls]
    if len(classes)!=1: raise ValueError(f'missing {cls}')
    methods=[n for n in classes[0].body if isinstance(n,ast.FunctionDef) and n.name==name]
    if len(methods)!=1: raise ValueError(f'missing {cls}.{name}')
    m=methods[0]; statements=m.body
    if at_end:
        lineno=m.end_lineno
    else:
        if ast.get_docstring(m): statements=statements[1:]
        if not statements: raise ValueError(f'empty method {name}')
        lineno=statements[0].lineno-1
    lines=s.splitlines(keepends=True)
    lines.insert(lineno,''.join('        '+line+'\n' if line else '\n' for line in code.splitlines()))
    return ''.join(lines)


def patch_client(s):
    # The documented upstream control/inference path is bypassed only when
    # the new opt-in bridge exists. No two schedulers for the same robot.
    s=one(s,'        self.camera_shape_dict = None\n        self.control_thread_timer.start()',
          '        self.camera_shape_dict = None\n        from client.core.rolling_rtc_bridge import maybe_create\n        self._rolling_rtc = maybe_create(self)\n        self.control_thread_timer.start()')
    s=one(s,'                    if self.is_inference_thread_running:\n                        self.realtime_data_manager.wait_for_next(',
          '                    if self.is_inference_thread_running and getattr(self, "_rolling_rtc", None) is None:\n                        self.realtime_data_manager.wait_for_next(')
    # Lossless transport in rolling mode, so WS and RAIL see identical RGB pixels.
    # Default legacy JPEG path is unchanged. Benchmark actual encoding cost.
    s=one(s,"        ext = '.png' if 'depth.' in key else '.jpg'\n",
          "        ext = '.png' if 'depth.' in key else '.jpg'\n        if getattr(self, '_rolling_rtc', None) is not None and self._rolling_rtc.cfg.get('lossless_images', True):\n            ext = '.png'\n")
    s=one(s,'        return key, memoryview(img_encoded) if encode_result else None',
          "        if getattr(self, '_rolling_rtc', None) is not None:\n            return key, img_encoded.tobytes() if encode_result else None\n        return key, memoryview(img_encoded) if encode_result else None")
    # Avoid shared-memory slot overwrite or stale metadata: V5 owns an
    # immutable copy of the whole acquired snapshot before enqueueing.
    s=one(s,'                encoded_observations = self.shared_memory_manager.encode_observation(observations)',
          '                if getattr(self, "_rolling_rtc", None) is not None:\n                    import copy\n                    encoded_observations = copy.deepcopy(observations)\n                else:\n                    encoded_observations = self.shared_memory_manager.encode_observation(observations)')
    s=one(s,'                if self.config.record.switch:\n                    packet_descriptors = observations.to_observation_descriptors()',
          '                if self.config.record.switch and getattr(self, "_rolling_rtc", None) is None:\n                    packet_descriptors = observations.to_observation_descriptors()')
    s=add_method(s,'VLAClient','start_recording','''if getattr(self, "_rolling_rtc", None) is not None:
    return self._rolling_rtc.start_recording()''')
    for name in ('stop_recording',):
        s=add_method(s,'VLAClient',name,'''if getattr(self, "_rolling_rtc", None) is not None:
    return self._rolling_rtc.stop_recording()''')
    for name in ('pause_recording','resume_recording'):
        s=add_method(s,'VLAClient',name,'''if getattr(self, "_rolling_rtc", None) is not None:
    raise RuntimeError("Rolling recording requires a contiguous episode; stop and start a new episode")''')
    s=one(s,'                infer_data, encoded_imgs = self._process_data(decoded_observations)',
          '                if getattr(self, "_rolling_rtc", None) is not None:\n                    self._rolling_rtc.record_observation(decoded_observations)\n                infer_data, encoded_imgs = self._process_data(decoded_observations)')
    # Keep the observation/instruction snapshot immutable in the rolling route.
    s=one(s,"                if isinstance(frame, dict) and isinstance(frame.get('obs'), dict):\n                    frame['obs']['language'] = [language]",
          "                if isinstance(frame, dict) and isinstance(frame.get('obs'), dict) and 'rolling_rtc' not in frame:\n                    frame['obs']['language'] = [language]")
    s=one(s,'        return infer_data, encoded_imgs', '''        if getattr(self, "_rolling_rtc", None) is not None:
            for key in ("rolling_rtc_episode_id", "rolling_rtc_capture_ns", "rolling_rtc_observation_step"):
                infer_data[key] = frame[key]
            # Explicit robot-driver canonical state, never guessed from dimensions.
            infer_data['obs']['state'] = np.asarray(frame['rolling_rtc_state']).copy()
        return infer_data, encoded_imgs''')
    for name in ('_inference_first','_inference_step'):
        s=add_method(s,'VLAClient',name,'''if getattr(self, "_rolling_rtc", None) is not None:
    return self._rolling_rtc.infer()''')
    s=add_method(s,'VLAClient','_control_thread_fun','''if getattr(self, "_rolling_rtc", None) is not None:
    return self._rolling_rtc.control()''')
    s=add_method(s,'VLAClient','start_control','''if getattr(self, "_rolling_rtc", None) is not None:
    if self._rolling_rtc.runtime.error:
        raise RuntimeError("Rolling RTC fault/stop: reset before restarting control")
    self._rolling_rtc.guard()''')
    for name in ('stop_control','close'):
        s=add_method(s,'VLAClient',name,'''if getattr(self, "_rolling_rtc", None) is not None:
    self._rolling_rtc.stop("control stopped", fault=False)''')
    s=add_method(s,'VLAClient','close','''if getattr(self, "_rolling_rtc", None) is not None:
    self._rolling_rtc.stop("control stopped", fault=False)
    self._rolling_rtc.stop_recording()''')
    for name in ('stop_observe','stop_inference','reset_sub_task','reset_task'):
        s=add_method(s,'VLAClient',name,'''if getattr(self, "_rolling_rtc", None) is not None:
    self.stop_control()''')
    s=add_method(s,'VLAClient','reset','''if getattr(self, "_rolling_rtc", None) is not None:
    if self._rolling_rtc.recorder is not None:
        raise RuntimeError("stop recording before reset")
    self.stop_control()
    self.stop_inference()''')
    s=add_method(s,'VLAClient','reset','''if getattr(self, "_rolling_rtc", None) is not None:
    self._rolling_rtc.reset()''',at_end=True)
    s=add_method(s,'VLAClient','reset_robot','''if getattr(self, "_rolling_rtc", None) is not None:
    if self._rolling_rtc.recorder is not None:
        raise RuntimeError("stop recording before robot reset")
    self.stop_control()
    self.stop_inference()
    result = self.robot.reset_robot(mode=mode)
    self.reset()
    return result''')
    s=one(s,'        status.update(self.realtime_data_manager.runtime_status)\n        return status',
          '        status.update(self.realtime_data_manager.runtime_status)\n        if getattr(self, "_rolling_rtc", None) is not None:\n            status["rolling_rtc"] = self._rolling_rtc.runtime.status()\n        return status')
    return s


def patch_server(s):
    s=add_method(s,'ModelVLA','infer','''if getattr(self.policy, "metadata", {}).get("rolling_rtc") is not None:
    from .rolling_rtc_adapter import infer_rolling
    return infer_rolling(self.policy, sequence)
if sequence and "rolling_rtc" in sequence[0]:
    raise ValueError("client requested V5 but server did not load a V5 checkpoint/config")''')
    if '        self.policy_metadata = self.policy.metadata' in s:
        s=one(s,'        self.policy_metadata = self.policy.metadata','''        self.policy_metadata = self.policy.metadata
        if self.policy_metadata.get("rolling_rtc") is not None:
            from .rolling_rtc_adapter import prewarm
            print("V5 offline cold/warm prewarm ms:", prewarm(self.policy))''')
    return s


def patch_server_core(s):
    return add_method(s,'VLAServer','__init__','''if getattr(getattr(model, "policy", None), "metadata", {}).get("rolling_rtc") is not None:
    if config.get("image_pad_and_resize", False):
        raise ValueError("V5 requires raw stereo geometry; disable RAIL server image_pad_and_resize")''')


def patch_recorder(s):
    # Verify upstream's real writer tuple and session contract before adding a
    # separate API. The normal observation/action queue remains untouched.
    for anchor in ("step_state, step_action, step_extra, step_teleop = self.record_queue.get(",
                   "def _get_recording_session_id(", "self.shared_data.running.is_set()"):
        if anchor not in s: raise ValueError(f"unsupported recorder source: {anchor}")
    node=next((x for x in ast.parse(s).body if isinstance(x,ast.ClassDef) and x.name=='DataRecordManager'),None)
    if node is None or any(getattr(x,'name',None)=='add_rolling_pair' for x in node.body):
        raise ValueError('unsupported/previously patched recorder')
    lines=s.splitlines(keepends=True)
    lines.insert(node.end_lineno,"\n    def add_rolling_pair(self, observation, action, extra, session_id):\n        if not self.shared_data.running.is_set() or session_id != self._get_recording_session_id():\n            raise RuntimeError('native recorder session changed')\n        self.record_queue.put((observation, action, extra, None))\n")
    return ''.join(lines)


def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',required=True,type=Path);p.add_argument('--dry-run',action='store_true');args=p.parse_args()
    repo=args.repo.resolve()
    changes={}
    for rel,fn in [('client/core/vla_client.py',patch_client),('server/models/openpi/pi05.py',patch_server),('server/core/vla_server.py',patch_server_core),('client/core/data_record_manager.py',patch_recorder)]:
        path=repo/rel;old=path.read_text();new=fn(old);compile(new,str(path),'exec');changes[rel]=(old,new)
    for src in (ROOT/'open-rail-overlay').rglob('*.py'):
        rel=str(src.relative_to(ROOT/'open-rail-overlay'));dst=repo/rel
        if dst.exists(): raise ValueError(f'refuse overwrite {dst}')
        new=src.read_text();compile(new,str(dst),'exec');changes[rel]=('',new)
    diff=''.join(''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile='a/'+rel,tofile='b/'+rel)) for rel,(old,new) in changes.items())
    print(f'Validated {len(changes)} files against local checkout; no model or hardware executed.')
    if args.dry_run: return
    backup=repo/'.rolling_rtc_v5_backup'
    if backup.exists(): raise ValueError('backup exists; refusing repeated install')
    backup.mkdir()
    for rel,(old,new) in changes.items():
        if old:
            dst=backup/rel;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_text(old)
    (backup/'changes.diff').write_text(diff)
    written=[]
    try:
        for rel,(old,new) in changes.items():
            dst=repo/rel;dst.parent.mkdir(parents=True,exist_ok=True)
            written.append(rel);dst.write_text(new)
    except BaseException:
        for rel in reversed(written):
            old,_=changes[rel];dst=repo/rel
            if old: dst.write_text(old)
            elif dst.exists():dst.unlink()
        raise
    print('V5 hooks installed. Disabled unless rolling_rtc.enabled=true; driver contract required.')

if __name__=='__main__': main()
