"""Offline checks with real small FE/OC and simulated transport; no paid API."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json
import subprocess
import sys
import tempfile
import types
import zipfile
import hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(ROOT/'code'),str(ROOT/'code/vendor')]
import numpy as np
from campaign_client import CampaignClient


def transport_test():
    class RateLimit(Exception):status_code=429
    class Clock:
        value=1000.
        def now(self):return self.value
        def sleep(self,n):self.value+=n
    class Backend:
        def __init__(self):self.calls=[];self.chat=types.SimpleNamespace(completions=self)
        def create(self,**payload):
            self.calls.append(payload)
            if len(self.calls)==1:raise RateLimit('offline simulated429')
            response=dict(model='deepseek-v4-1-flash-261017',id='OFFLINE',usage=dict(prompt_tokens=1,completion_tokens=1,total_tokens=2))
            return types.SimpleNamespace(model_dump=lambda **_:response,choices=[types.SimpleNamespace(finish_reason='stop',message=types.SimpleNamespace(content='{"ok":true}'))])
    config=json.loads((ROOT/'protocol.json').read_text())['API'];config=dict(config,max_api_calls=2)
    with tempfile.TemporaryDirectory(prefix='paper_init_api_') as tmp:
        backend=Backend();clock=Clock();client=CampaignClient(Path(tmp),config,backend=backend,clock=clock.now,sleep=clock.sleep)
        assert client.call('test',[dict(role='user',content='offline')],dict(type='json_object'))=={'ok':True}
        assert client.budget()['attempts']==2
        assert all(x['reasoning_effort']=='low' and x['extra_body']=={'thinking':{'type':'enabled'}} for x in backend.calls)
        count=len(backend.calls)
        try:client.call('over_cap',[dict(role='user',content='offline')],dict(type='json_object'))
        except RuntimeError:pass
        else:raise AssertionError('API cap not enforced')
        assert len(backend.calls)==count
        # A restart must reconstruct the same attempts from archived receipts.
        restored=CampaignClient(Path(tmp),config,backend=backend,clock=clock.now,sleep=clock.sleep)
        assert restored.budget()['attempts']==2
    class Unauthorized(Exception):status_code=401
    class RejectedBackend:
        def __init__(self):self.calls=0;self.chat=types.SimpleNamespace(completions=self)
        def create(self,**payload):self.calls+=1;raise Unauthorized('offline401')
    with tempfile.TemporaryDirectory(prefix='paper_init_stop_') as tmp:
        backend=RejectedBackend();clock=Clock();client=CampaignClient(Path(tmp),config,backend=backend,clock=clock.now,sleep=clock.sleep)
        try:client.call('authfail',[dict(role='user',content='offline')],dict(type='json_object'))
        except RuntimeError:pass
        else:raise AssertionError('Permanent failure was not raised')
        assert (Path(tmp)/'API_STOP_REQUESTED.json').exists()
        try:client.call('must_not_send',[dict(role='user',content='offline')],dict(type='json_object'))
        except InterruptedError:pass
        else:raise AssertionError('Subsequent calls not stopped')
        assert backend.calls==1
    return dict(low_payload=True,transient_429_retry=True,retries_count_against_cap=True,restart_budget_reconstruction=True,permanent_auth_failure_stops_subsequent_calls=True,actual_network_calls=0)


def main():
    checks=transport_test()
    out=ROOT/'validation/offline_controlled'
    # Immutable code identity prevents an older local diagnostic from mixing
    # with a newly edited package. Tests use their own ignored output.
    if (out/'config.json').exists():
        import shutil
        shutil.rmtree(out)
    subprocess.run([sys.executable,str(ROOT/'run.py'),'--stage','prepare'],check=True)
    subprocess.run([sys.executable,str(ROOT/'run.py'),'--profile','controlled','--workers','2','--limit','1','--max-step','52','--diagnostic-fake-api','--output',str(out)],check=True)
    p=json.loads((out/'progress.json').read_text());assert p['planned']==p['terminal']==23 and p['counts']=={'max_steps':23}
    states=list((out/'tasks').glob('*/*/state_0000.npz'));assert len(states)==23
    vf=json.loads((ROOT/'tasks.json').read_text())[0]['volume_fraction']
    for path in states:
        with np.load(path,allow_pickle=False) as a:assert abs(float(a['density'].mean())-vf)<1e-8
        result=json.loads((path.parent/'result.json').read_text());assert result['diagnostic_only'] and result['step']==52
        meta=json.loads((path.parent/'initializer.json').read_text())
        if result['method'].startswith('S_'):assert meta['outside_mask_exactly_preserved']
        if result['method'].startswith('D_') and not result['method'].startswith('D_GRID_RAW_'):assert meta['all_terminal_blocks_connected']
    bad=subprocess.run([sys.executable,str(ROOT/'run.py'),'--max-step','2000'],capture_output=True,text=True);assert bad.returncode==2 and 'invalid choice' in bad.stderr
    # Roundtrip every new output file through multiple ZIP parts.
    from export_results import export
    before=set((ROOT/'exports').glob('*')) if (ROOT/'exports').exists() else set()
    export(out,part_mb=.1)
    dest=next(iter(set((ROOT/'exports').glob('*'))-before));manifest=json.loads((dest/'RETURN_MANIFEST.json').read_text())
    for name,h in manifest['parts'].items():assert hashlib.sha256((dest/name).read_bytes()).hexdigest()==h
    for name,row in manifest['files'].items():
        with zipfile.ZipFile(dest/row['part']) as z:assert hashlib.sha256(z.read(name)).hexdigest()==row['sha256']
    checks.update(configurations=23,real_OC_limit=52,all_initial_physical_volumes_passed=True,masked_design_outside_preserved=True,repair_terminal_connectivity=True,CLI_rejects_2000=True,split_export_roundtrip=True,actual_paid_API_calls=0,diagnostic_not_production=True)
    (ROOT/'validation/SELF_TEST.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2)+'\n')
    print('OFFLINE SELF TEST PASSED',json.dumps(checks,ensure_ascii=False))


if __name__=='__main__':main()
