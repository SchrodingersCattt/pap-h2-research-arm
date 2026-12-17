import json,subprocess,os
from pathlib import Path
root=Path('/aisi-nas/researcher/personal/pap-h2')
old=json.loads((root/'runtime/heating_ramping/ft_iter7/submission/reacnet_reroute_srwxx_manifest.json').read_text())
queue='QUEUE_ID'; flavor='ml.pni3ln.8xlarge'; records=[]
for item in old['records']:
 tag=item['variant'].replace('si-linear-ramp-',''); oldcfg=Path(item['config']); task=f'paph2-ft7-reacnet-{tag}-xu-srwxx'; cfg=oldcfg.with_name(task+'.yaml')
 text=oldcfg.read_text().replace('TaskName: '+item['task_name'],'TaskName: '+task).replace('ml.pni3ln.8xlarge',flavor).replace('--executable /aisi-nas/researcher/conda_env/deepmd-dpa4-t211/bin/reacnetgenerator','--executable /aisi-nas/researcher/personal/pap-h2/scripts/reacnetgenerator_xu_adapter.py')
 cfg.write_text(text)
 out=subprocess.run(['/root/.volc/bin/volc','ml_task','submit','-c',str(cfg),'-q',queue,'-n',task,'-o','json'],env={**os.environ,'PATH':'/root/.volc/bin:'+os.environ.get('PATH','')},capture_output=True,text=True)
 if out.returncode: raise SystemExit(out.stdout+out.stderr)
 reply=json.loads(out.stdout.strip().splitlines()[-1]); records.append({'task_name':task,'task_id':reply['Id'],'variant':item['variant'],'queue_id':queue,'flavor':flavor,'adapter':str(root/'scripts/reacnetgenerator_xu_adapter.py'),'input_manifest':item['input_manifest'],'output_dir':item['output_dir'],'config':str(cfg)}); print(json.dumps(records[-1]),flush=True)
payload={'schema_version':1,'campaign':'heating_ramping','stage':'reacnet','adapter':'xu-yu-zu-header-only','reroute_from':old['records'],'queue_id':queue,'flavor':flavor,'records':records,'status':'submitted'}
(root/'runtime/heating_ramping/ft_iter7/submission/reacnet_xu_submission_manifest.json').write_text(json.dumps(payload,indent=2)+'\n')
