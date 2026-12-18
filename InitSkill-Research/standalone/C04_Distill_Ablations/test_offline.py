"""Inspect both teachers' actual inputs without an API key or network."""
import run
import tempfile
from pathlib import Path
from types import SimpleNamespace
import distill as d
import json
import fields
from common import read,MODEL

class Mock(d.JointArk):
    def __init__(self):
        self.client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=self.ask)))
        self.pacer=SimpleNamespace(wait=lambda:None)
    def ask(self,**opts):
        system=opts['messages'][0]['content']
        obj=json.loads(opts['messages'][1]['content'])
        if 'branch' in obj:
            answer={'formula':dict(fields.F['formula'],k=int(obj['branch'][1])),'reason':'fixture'}
            if 'evidence' not in obj:answer['table']=[.2]*16
        elif 'regions' in obj:
            answer=dict(action='global',alpha=.98)
        else:
            keys=d.REVIEW if 'contrasts' in obj else d.WINS if 'wins' in obj else d.pr.SECTIONS
            answer=dict.fromkeys(keys,'Controlled offline test.')
        return SimpleNamespace(model_dump=lambda **kw:dict(model=MODEL,choices=[dict(finish_reason='stop',
            message=dict(content=json.dumps(dict(candidates=[answer]))))]))

def main():
    run.verify()
    api=Mock()
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp)
        a=d.stage1(api,out,True)
        guides=d.stage2(api,out)
        def payload(k):
            return json.loads(read(out/'requests'/k/'request.json')['messages'][1]['content'])
        for j in '123':
            assert set(payload('no_history'+j))=={'branch','direction'}
            assert payload('history'+j)['evidence']['cases']==792
        assert len(a['single'])==1 and payload('single')==payload('history3')
        assert payload('no_actions')=={}
        assert set(payload('positive_only'))=={'hypotheses'}
        assert set(payload('reviewed'))=={'reviews','stats'}
        assert len(payload('positive_only')['hypotheses'])==6
        assert len(list((out/'requests').glob('*/decision.json')))==22
        fields.load()
        k,m,p,refs,make=fields.prepare(200)
        x=make(fields.F)
        data,masks=d.policy.describe(m,p,x,refs,fields.F['formula'],None)
        for name,guide in guides.items():
            y,info=d.online(api,out/'id',name,data,guide,m,p,x,refs,masks)
            assert info['action']=='global' and abs(m.physical(y).mean()-m.target)<=1e-8
        print('PASS: 22 teacher calls and 3 online calls simulated. No network.')
if __name__=='__main__':main()
