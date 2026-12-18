"""Network-free regression test for the two decision arms and paired reporting."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import run as r

class Fake(r.ex.JointArk):
    def __init__(self,*args):
        self.pacer=SimpleNamespace(wait=lambda:None)
        self.client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=self.ask)))
    def ask(self,**kw):
        guided='## Diagnose F' in kw['messages'][0]['content']
        item=dict(action='global',alpha=.98) if guided else dict(action='keep')
        return SimpleNamespace(model_dump=lambda **k:dict(model=r.MODEL,
            choices=[dict(finish_reason='stop',message=dict(content=json.dumps(dict(candidates=[item]))))]))
    def close(self):pass

def test_pair():
    with TemporaryDirectory() as tmp,patch.object(r.ex,'JointArk',Fake):
        out=Path(tmp)
        row=r.rows(r.ROOT/'data/id.jsonl')[1]
        with r.zipfile.ZipFile(r.ROOT/'data/id.zip') as z:
            for a in row['assets'].values():z.extract(a['path'],out/'data')
        r.setup('id',out)
        g=r.compute(1,row,out,'all',None,True)
        assert g[-2]['field']==g[-3]['field'] and g[-2]['action']=='keep'
        assert g[-1]['action']=='global'
        assert r.ex.prompt(r.GUIDED,[])==r.ex.SKILL+r.ex.GUIDE
        root=out/'cases'/row['source_task_id']
        requests=[r.read(root/a/'requests/edit/request.json') for a in ['blind','guided']]
        assert requests[0]['messages'][1]==requests[1]['messages'][1]
        assert '## Diagnose F' not in requests[0]['messages'][0]['content']
        # Synthetic summary inputs exist only inside this temporary test.
        for item in g:item.update(status='converged',T500=100)
        g[-1]['T500']=90
        r.dump(out/'config.json',dict(test=True))
        report=out/'test'
        report.mkdir()
        r.dump(report/'config.json',dict(test=True))
        r.summarize(report,[g],False)
        assert r.read(report/'summary.json')['all']['F + skill vs F + LLM']['mean_steps_saved']==10
        print('Offline paired decision test passed.')

if __name__=='__main__':test_pair()
