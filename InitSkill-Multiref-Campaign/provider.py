"""Portable adapter that preserves the experiment's request receipts and identity."""
from pathlib import Path
import re
import shlex
import time
from urllib.parse import urlparse

from initskill.methods.report07_complete_v1.common import MODEL, read, dump, digest
from locking import flock, LOCK_EX


class APIRequestError(RuntimeError):
    pass


def read_credentials(path):
    values = {}
    for line in Path(path).read_text(encoding='utf-8-sig').splitlines():
        m = re.match(r'^\s*(?:export\s+)?(MODEL_API_KEY|MODEL_API_BASE_URL)\s*=\s*(.*)$', line)
        if m:
            parts = shlex.split(m[2], comments=True)
            if len(parts) != 1:
                raise ValueError('Invalid credential setting')
            values[m[1]] = parts[0]
    if not all(values.get(k) for k in ('MODEL_API_KEY', 'MODEL_API_BASE_URL')):
        raise ValueError('Missing model credential/base URL')
    return values


class BaseClient:
    def __init__(self,out,protocol,env,*,reasoning_effort="low", request_pacer=None):
        if reasoning_effort not in ("low", "high", "none"):
            raise ValueError("Unsupported thinking effort")
        self.reasoning_effort=reasoning_effort
        self.request_pacer=request_pacer
        self.thinking="disabled" if reasoning_effort=="none" else "enabled"
        self.out=Path(out);self.protocol=protocol;self.env_file=Path(env);self.credentials=read_credentials(env)
        if urlparse(self.credentials['MODEL_API_BASE_URL']).hostname!='ark.cn-beijing.volces.com':raise ValueError('Provider differs from frozen model protocol')
    def call(self,job,system,value,schema=None):
        if not job or Path(job).name!=job:raise ValueError('Simple job ID required')
        from openai import OpenAI,DefaultHttpxClient
        request=dict(model=MODEL,messages=[dict(role='system',content=system+' Return one JSON object only, no markdown.'),
                     dict(role='user',content=__import__('json').dumps(value,ensure_ascii=False,allow_nan=False))],
                     thinking=dict(type=self.thinking),max_tokens=self.protocol.output_tokens,
                     temperature=.2,response_format=dict(type='json_object'))
        if self.thinking=='enabled':request['reasoning_effort']=self.reasoning_effort
        if schema is not None:request['response_format']=dict(type='json_schema',json_schema=dict(name='initialization_decision',strict=True,schema=schema))
        identity=digest(request);folder=self.out/'requests'/job;self.out.mkdir(parents=True,exist_ok=True)
        with (self.out/'.api.lock').open('a+') as lock:
            flock(lock,LOCK_EX)
            if (folder/'attempt.json').exists():
                if read(folder/'attempt.json')['identity']!=identity:raise ValueError('Changed paid request')
                if not (folder/'receipt.json').exists() or read(folder/'receipt.json')['status']!='received':raise APIRequestError('Unsettled or failed request; no automatic replay')
                return read(folder/'parsed.json')
            if len(list((self.out/'requests').glob('*/attempt.json')))>=self.protocol.api_calls:raise APIRequestError('API call cap reached')
            if len(__import__('json').dumps(request).encode())>(1000000 if job.startswith('improve_skill_') else 250000):raise ValueError('Prompt size cap')
            folder.mkdir(parents=True,exist_ok=False);dump(folder/'request.json',request);dump(folder/'attempt.json',dict(identity=identity,started_unix=time.time()))
        if self.request_pacer is not None:
            self.request_pacer.reserve()
        print('API',job,'flash4.1',self.reasoning_effort,flush=True);started=time.monotonic();raw={}
        try:
            payload={k:v for k,v in request.items() if k!='thinking'};payload['extra_body']={'thinking':request['thinking']}
            with OpenAI(api_key=self.credentials['MODEL_API_KEY'],base_url=self.credentials['MODEL_API_BASE_URL'],max_retries=0,
                        timeout=600,http_client=DefaultHttpxClient(follow_redirects=False)) as api:
                response=api.chat.completions.create(**payload)
            raw=response.model_dump(mode='json');dump(folder/'response.json',raw)
            if raw['model']!=MODEL or raw['choices'][0]['finish_reason']!='stop':raise ValueError('Model mismatch/truncated response')
            parsed=__import__('json').loads(raw['choices'][0]['message']['content'],parse_constant=lambda _:(_ for _ in ()).throw(ValueError('Nonfinite JSON')))
            if not isinstance(parsed,dict):raise ValueError('JSON object required')
            dump(folder/'parsed.json',parsed);dump(folder/'receipt.json',dict(status='received',model=raw['model'],response_id=raw['id'],
                 requested_effort=self.reasoning_effort,thinking=self.thinking,usage=raw.get('usage'),seconds=time.monotonic()-started))
            return parsed
        except Exception as exc:
            if self.request_pacer is not None and getattr(exc,'status_code',None)==429:
                self.request_pacer.cool_down()
            dump(folder/'receipt.json',dict(status='invalid_response' if raw else 'request_failed',error_type=type(exc).__name__,
                 http_status=getattr(exc,'status_code',None),usage=raw.get('usage'),seconds=time.monotonic()-started))
            raise APIRequestError('API outcome recorded; no automatic replay') from None


class Client(BaseClient):
    """Audited bounded recovery; malformed action priors are never resampled."""
    def call(self,job,system,value,schema=None):
        from dataclasses import replace
        name=job;budget=self.protocol.output_tokens
        for attempt in range(4):
            folder=self.out/'requests'/name
            if (folder/'attempt.json').exists():budget=read(folder/'request.json')['max_tokens']
            client=BaseClient(self.out,replace(self.protocol,output_tokens=budget),self.env_file,
                              reasoning_effort=self.reasoning_effort, request_pacer=self.request_pacer)
            try:return BaseClient.call(client,name,system,value,schema)
            except APIRequestError:
                if not (folder/'receipt.json').exists():raise
                receipt=read(folder/'receipt.json')
                response=read(folder/'response.json') if (folder/'response.json').exists() else {}
                if attempt==3:raise
                if job.startswith('improve_skill_') and response.get('model')==MODEL and response.get('choices',[{}])[0].get('finish_reason')=='length' and budget<48000:
                    budget=min(48000,budget*2);kind='length'
                elif receipt.get('status')=='request_failed' and receipt.get('http_status') in (429,500,502,503,504):kind='http'
                else:raise
                next_name=job+f'_{kind}_recovery{attempt+1:02d}'
                dump(self.out/'recovery_events'/f'{next_name}.json',dict(original=job,previous=name,next=next_name,output_tokens=budget))
                if kind=='http' and not (self.out/'requests'/next_name/'attempt.json').exists():time.sleep(min(45,5*3**attempt))
                name=next_name
        raise APIRequestError('Bounded recovery exhausted')
