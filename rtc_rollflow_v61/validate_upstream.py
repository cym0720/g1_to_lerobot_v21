#!/usr/bin/env python3
"""Run native suites in isolated checkouts; preserve evidence, never report skips as pass.
Requires user-provided full source and fully installed isolated Python environments.
Does NOT start a hardware controller or claim full integration from pytest alone.
"""
import argparse
import json
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rail',required=True,type=Path,help='clean full Open-RAIL checkout')
    p.add_argument('--openpi',required=True,type=Path,help='clean full RTC-capable OpenPI base checkout')
    p.add_argument('--rail-python',required=True,type=Path,help='absolute Python executable in prepared RAIL environment')
    p.add_argument('--openpi-python',required=True,type=Path,help='absolute Python executable in prepared OpenPI environment')
    p.add_argument('--weights',type=Path,help='converted verified pi05_base checkpoint root; omit => BLOCKED')
    p.add_argument('--config',default='pi05_teleavatar_v2_rolling_rtc_torch')
    p.add_argument('--report-dir',required=True,type=Path)
    a=p.parse_args(); out=a.report_dir.resolve();out.mkdir(parents=True,exist_ok=False)
    for name in ('rail_python','openpi_python'):
        v=getattr(a,name)
        if not v.is_absolute() or not v.is_file():p.error(f'{name} must be an absolute executable path')
    report={};
    def run(name,args,cwd,env=None,junit=None):
        args=list(map(str,args));start=time.monotonic();f=out/(name+'.log')
        print(name,flush=True)
        with f.open('w') as log:
            log.write('cwd='+str(cwd)+'\ncommand='+repr(args)+'\n');log.flush()
            try:code=subprocess.run(args,cwd=cwd,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
            except OSError as e:log.write(str(e)+'\n');code=127
        item={'command':args,'exit_code':code,'seconds':round(time.monotonic()-start,2),'status':'PASS' if code==0 else 'FAIL_OR_BLOCKED','log':f.name}
        if junit is not None:
            try:
                tree=ET.parse(junit); cases=list(tree.iter('testcase'))
                counts={'tests':len(cases),'skipped':sum(x.find('skipped') is not None for x in cases),'failures':sum(x.find('failure') is not None or x.find('error') is not None for x in cases)}
                item.update(counts)
                if not cases or counts['skipped'] or counts['failures']:item['status']='INCOMPLETE_OR_FAILED'
            except (OSError,ET.ParseError):item['status']='INCOMPLETE_OR_FAILED'
        report[name]=item
        (out/'results.json').write_text(json.dumps(report,indent=2))
        return item['status']=='PASS'
    def suite(name,py,cwd,paths):
        xml=out/(name+'.xml');env=os.environ.copy();env['PYTHONPATH']=os.pathsep.join(map(str,paths))
        return run(name,[py,'-m','pytest','-q','-m','not manual','--junitxml',xml],cwd,env,junit=xml)
    def snapshot(source,dest,name):
        source=source.resolve()
        if not (source/'.git').is_dir(): raise ValueError(f'{source} must be full git checkout')
        revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=source,text=True).strip()
        dirty=subprocess.check_output(['git','status','--porcelain'],cwd=source,text=True)
        if dirty:raise ValueError(f'{source} must be clean; commit or stash changes first')
        report[name+'_source']={'path':str(source),'commit':revision}
        shutil.copytree(source,dest,ignore=shutil.ignore_patterns('.venv','venv','__pycache__','.pytest_cache','checkpoints','outputs'),symlinks=True)
    with tempfile.TemporaryDirectory(prefix='rolling-release-') as tmp:
        rail=Path(tmp)/'rail';pi=Path(tmp)/'openpi'
        snapshot(a.rail,rail,'rail');snapshot(a.openpi,pi,'openpi')
        pipaths=[pi/'src',pi/'packages/openpi-client/src'];railpaths=[rail,*pipaths]
        suite('openpi_baseline',a.openpi_python,pi,pipaths)
        suite('rail_baseline',a.rail_python,rail,railpaths)
        if run('openpi_patch_check',['git','apply','--check',ROOT/'openpi_v61.patch'],pi) and run('openpi_patch',['git','apply',ROOT/'openpi_v61.patch'],pi):
            suite('openpi_patched',a.openpi_python,pi,pipaths)
            if a.weights:
                env=os.environ.copy();env['PYTHONPATH']=os.pathsep.join(map(str,pipaths))
                run('pi05_real_preflight',[a.openpi_python,'scripts/rolling_torch_preflight.py','--config',a.config,'--weights',a.weights.resolve(),'--forward','--backward','--real-batch'],pi,env)
            else:report['pi05_real_preflight']={'status':'BLOCKED','reason':'no --weights'}
            if run('rail_patch_check',[sys.executable,ROOT/'install_open_rail.py','--repo',rail,'--dry-run'],rail) and run('rail_patch',[sys.executable,ROOT/'install_open_rail.py','--repo',rail],rail):
                suite('rail_patched',a.rail_python,rail,railpaths)
    # These are deliberately not automatic: actual model, controller, dataset and UI must be audited.
    for key in ('manual_native_tests','rail_native_server_client_sim','native_recording_disk_and_replay','native_visualization','hardware_feedback_and_closed_loop','learned_checkpoint_long_roll'):
        report[key]={'status':'NOT_RUN','reason':'requires target system/operator; follow ACCEPTANCE.md'}
    (out/'results.json').write_text(json.dumps(report,indent=2)); print(out/'results.json')
    return 1 if any(x.get('status') not in (None,'PASS') for x in report.values()) else 0

if __name__=='__main__':raise SystemExit(main())
