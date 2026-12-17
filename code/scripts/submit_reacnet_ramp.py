import csv,json,subprocess,os
from pathlib import Path
root=Path('/aisi-nas/researcher/personal/pap-h2')
rows=list(csv.DictReader((root/'manifests/linear_ramp_experiments.csv').open()))
queue='QUEUE_ID'
configs=root/'runtime/heating_ramping/ft_iter7/submission/reacnet_configs'; configs.mkdir(parents=True,exist_ok=True)
records=[]
for tag,variant in [('0p2ps','si-linear-ramp-0p2ps'),('2ps','si-linear-ramp-2ps'),('10ps','si-linear-ramp-10ps')]:
 sel=[r for r in rows if r['variant']==variant]
 mp=root/f'manifests/linear_ramp_{tag}.csv'
 with mp.open('w',newline='') as h:
  w=csv.DictWriter(h,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(sel)
 task=f'paph2-ft7-reacnet-{tag}'
 cfg=configs/(task+'.yaml')
 cfg.write_text(f'''TaskName: {task}
Entrypoint: |
  export PATH=/aisi-nas/researcher/conda_env/deepmd-dpa4-t211/bin:$PATH
  cd /aisi-nas/researcher/personal/pap-h2
  python scripts/run_reacnet.py --input-manifest manifests/linear_ramp_{tag}.csv --output-dir runtime/reacnet/ft_iter7/{variant} --structures-manifest manifests/structures_manifest.yaml --executable /aisi-nas/researcher/conda_env/deepmd-dpa4-t211/bin/reacnetgenerator --items species,reactions --nproc 16 --workers 1 --stepinterval 1 --maxspecies 50 --use-ase --ase-cutoff-mult 1.2 --ase-pair-cutoffs "K-H:0,K-C:0,K-N:0,K-O:0,K-Cl:0,K-K:0"
Framework: "Custom"
TaskRoleSpecs:
  - RoleName: "worker"
    RoleReplicas: 1
    Flavor: "ml.r3i.8xlarge"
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
 out=subprocess.run(['/root/.volc/bin/volc','ml_task','submit','-c',str(cfg),'-q',queue,'-n',task,'-o','json'],env={**os.environ,'PATH':'/root/.volc/bin:'+os.environ.get('PATH','')},text=True,capture_output=True)
 if out.returncode: raise SystemExit(out.stdout+out.stderr)
 reply=json.loads(out.stdout.strip().splitlines()[-1]); records.append({'task_name':task,'task_id':reply['Id'],'variant':variant,'input_manifest':str(mp),'output_dir':str(root/f'runtime/reacnet/ft_iter7/{variant}')}); print(json.dumps(records[-1]),flush=True)
payload={'schema_version':1,'campaign':'heating_ramping','stage':'reacnet','records':records,'status':'submitted'}
(root/'runtime/heating_ramping/ft_iter7/submission/reacnet_submission_manifest.json').write_text(json.dumps(payload,indent=2)+'\n')
