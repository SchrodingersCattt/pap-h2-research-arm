#!/usr/bin/env python3
"""Submit one Volc GPU task per linear-ramp/material trajectory."""
from __future__ import annotations
import json, os, subprocess
from pathlib import Path
ROOT=Path('/aisi-nas/researcher/personal/pap-h2')
QUEUE='QUEUE_ID'
MATS=('DAP-2','PAP-2','PAP-H2')
RAMPS=(('0.2','0p2ps'),('2.0','2ps'),('10.0','10ps'))
BASE=ROOT/'runtime/heating_ramping/ft_iter7/submission'
CONFIG_DIR=BASE/'parallel_configs'

def config(name, material, ramp):
    return f'''TaskName: {name}
Entrypoint: |
  bash /aisi-vepfs/researcher/personal/pap-h2/scripts/run_one_linear_ramp_ft_iter7.sh {material} {ramp}
Framework: "PyTorchDDP"
TaskRoleSpecs:
  - RoleName: "worker"
    RoleReplicas: 1
    Flavor: "ml.pni2l.3xlarge"
ActiveDeadlineSeconds: 86400
Storages:
  - Type: "Nas"
    MountPath: "/aisi-nas"
    NasId: "NAS_ID"
  - Type: "Nas"
    MountPath: "/aisi-vepfs"
    NasId: "NAS_ID"
ImageUrl: "vemlp-cn-beijing.cr.volces.com/preset-images/python:3.12-ubuntu22.04"
CacheType: "Cloudfs"
Priority: 4
RetryOptions:
  EnableRetry: false
DiagOptions:
  - Name: EnvironmentalDiagnosis
    Enable: false
  - Name: PythonDetection
    Enable: false
  - Name: LogDetection
    Enable: false
  - Name: PySpyDump
    Enable: false
'''

def main():
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    records=[]
    env=dict(os.environ); env['PATH']='/root/.volc/bin:'+env.get('PATH','')
    for material in MATS:
        for ramp,tag in RAMPS:
            task=f'paph2-ft7-ramp-{tag}-{material.lower().replace("-","")}-seed26083101'
            cfg=CONFIG_DIR/(task+'.yaml'); cfg.write_text(config(task,material,ramp))
            cmd=['/root/.volc/bin/volc','ml_task','submit','-c',str(cfg),'-q',QUEUE,'-n',task,'-o','json']
            proc=subprocess.run(cmd,cwd=ROOT,env=env,text=True,capture_output=True)
            if proc.returncode:
                raise RuntimeError(f'{task} submission failed: {proc.stdout}\n{proc.stderr}')
            try: reply=json.loads(proc.stdout.strip().splitlines()[-1])
            except Exception as exc: raise RuntimeError(f'Cannot parse {task}: {proc.stdout}') from exc
            records.append({'task_name':task,'task_id':reply['Id'],'material':material,'ramp_ps':float(ramp),'variant':f'si-linear-ramp-{tag}','config':str(cfg)})
            print(json.dumps(records[-1]),flush=True)
    payload={'schema_version':1,'campaign':'heating_ramping','model':'ft_iter7','variant_family':'si-linear-ramp','queue_id':QUEUE,'records':records,'record_count':len(records),'status':'submitted'}
    path=BASE/'parallel_submission_manifest.json'; path.write_text(json.dumps(payload,indent=2)+'\n'); print(json.dumps({'manifest':str(path),'records':len(records)},indent=2))
if __name__=='__main__': main()
