import json,subprocess,os
from pathlib import Path
root=Path('/aisi-nas/researcher/personal/pap-h2'); queue='QUEUE_ID'; flavor='ml.pni3ln.8xlarge'; records=[]
for tag,variant in [('0p2ps','si-linear-ramp-0p2ps'),('2ps','si-linear-ramp-2ps'),('10ps','si-linear-ramp-10ps')]:
 task=f'paph2-ft7-analysis-{tag}-srwxx'; cfg=root/f'runtime/heating_ramping/ft_iter7/submission/analysis_{tag}_srwxx.yaml'
 cfg.write_text(f'''TaskName: {task}
Entrypoint: |
  export PATH=/aisi-nas/researcher/conda_env/deepmd-dpa4-t211/bin:$PATH
  cd /aisi-nas/researcher/personal/pap-h2
  python scripts/analyze_heating.py --input-manifest runtime/reacnet/ft_iter7/{variant}/run_manifest.json --config configs/heating_analysis_variants.yaml --structures-manifest manifests/structures_manifest.yaml --output-dir data/heating/ft_iter7/{variant} --items species,persistent,pathways,h2hpz,qa
Framework: "Custom"
TaskRoleSpecs:
  - RoleName: "worker"
    RoleReplicas: 1
    Flavor: "{flavor}"
ActiveDeadlineSeconds: 21600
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
''')
 out=subprocess.run(['/root/.volc/bin/volc','ml_task','submit','-c',str(cfg),'-q',queue,'-n',task,'-o','json'],env={**os.environ,'PATH':'/root/.volc/bin:'+os.environ.get('PATH','')},capture_output=True,text=True)
 if out.returncode: raise SystemExit(out.stdout+out.stderr)
 reply=json.loads(out.stdout.strip().splitlines()[-1]); records.append({'task_name':task,'task_id':reply['Id'],'variant':variant,'queue_id':queue,'flavor':flavor,'output_dir':str(root/f'data/heating/ft_iter7/{variant}'),'config':str(cfg)}); print(json.dumps(records[-1]),flush=True)
(root/'runtime/heating_ramping/ft_iter7/submission/analysis_submission_manifest.json').write_text(json.dumps({'schema_version':1,'stage':'analysis','queue_id':queue,'flavor':flavor,'records':records,'status':'submitted'},indent=2)+'\n')
