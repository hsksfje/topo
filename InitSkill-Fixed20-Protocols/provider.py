"""Audited Ark requests with bounded retries and independently paced concurrency."""
from pathlib import Path
from threading import Event, Lock
from urllib.parse import urlparse
import json
import os
import shlex
import time

from initskill.methods.report07_complete_v1.common import MODEL, digest, dump, read

BASE = 'https://ark.cn-beijing.volces.com/api/v3'


def load_credentials(path):
    auth = {k: os.environ[k] for k in ('MODEL_API_KEY', 'MODEL_API_BASE_URL') if k in os.environ}
    if 'MODEL_API_KEY' not in auth and os.environ.get('ARK_API_KEY'):
        auth['MODEL_API_KEY'] = os.environ['ARK_API_KEY']
    if path is not None:
        for line in Path(path).read_text(encoding='utf-8-sig').splitlines():
            name, sep, value = line.removeprefix('export ').partition('=')
            if sep and name.strip() in ('MODEL_API_KEY', 'MODEL_API_BASE_URL'):
                words = shlex.split(value, comments=True)
                if len(words) != 1:
                    raise ValueError('Invalid credential field in env file')
                auth[name.strip()] = words[0]
    url = urlparse(auth.get('MODEL_API_BASE_URL',BASE))
    if (auth.get('MODEL_API_KEY') in (None, '', 'YOUR_ARK_API_KEY') or url.scheme!='https'
            or url.netloc!='ark.cn-beijing.volces.com' or url.path.rstrip('/')!='/api/v3'
            or url.params or url.query or url.fragment):
        raise ValueError('Expected MODEL_API_KEY and official HTTPS Ark endpoint')
    return auth['MODEL_API_KEY'],url.geturl()


class Pacer:
    def __init__(self, interval):
        self.interval = interval
        self.ready = 0.
        self.lock = Lock()

    def wait(self):
        while True:
            with self.lock:
                now = time.monotonic()
                left = self.ready-now
                if left<=0:
                    self.ready = now+self.interval
                    return
            time.sleep(min(left,1.))

    def backoff(self, seconds):
        with self.lock:
            self.ready = max(self.ready,time.monotonic()+seconds)


class Ark:
    def __init__(self, env_file, interval, *, retry_failed=False):
        from openai import DefaultHttpxClient,OpenAI
        key,url = load_credentials(env_file)
        self.client = OpenAI(api_key=key,base_url=url,max_retries=0,timeout=600,
                             http_client=DefaultHttpxClient(follow_redirects=False))
        self.pacer = Pacer(interval)
        self.retry_failed = retry_failed
        self.authorization_failed = Event()

    def close(self):
        self.client.close()

    def request_candidates(self, case, label, inputs, count, guidance, validate_item,
                           *, budget, retry_budget=18000, model=MODEL, retry_invalid=False):
        request = dict(model=model,thinking={'type':'enabled'},reasoning_effort='low',
                       temperature=.2,response_format={'type':'json_object'},
                       messages=[dict(role='system',content=guidance),
                                 dict(role='user',content=json.dumps(inputs,ensure_ascii=False,allow_nan=False))])
        identity = digest(request)
        cycle = 0
        root = case/'requests'/label
        folder = root
        while (cache := folder/'decision.json').is_file():
            result = read(cache)
            if result['identity']!=identity:
                raise ValueError('Cached request or physics differs')
            if result['status'] == 'ok' or not (self.retry_failed and retry_invalid):
                return result
            cycle += 1
            folder = root/f'retry_{cycle:03d}'
        folder.mkdir(parents=True,exist_ok=True)
        first = folder/'request.json'
        if first.is_file() and read(first)!=request:
            raise ValueError('Request payload changed during resume')
        dump(first,request)
        reason = 'no_valid_reply'
        recipes = [None]*count
        parse_errors = []
        receipts = []
        attempt_diagnostics = []

        def record(status, errors=()):
            detail = dict(attempt=attempt + 1, status=status, errors=list(errors))
            attempt_diagnostics.append(detail)
            if retry_invalid:
                dump(target/'validation.json', detail)

        for attempt in range(4):
            target = folder/f'attempt_{attempt+1}'
            receipt = target/'receipt.json'
            sent = target/'started.json'
            raw_path = target/'response.json'
            raw = None
            if receipt.is_file():
                entry=read(receipt)
                raw=read(raw_path) if raw_path.is_file() else None
            elif sent.is_file():
                # Preserve an uncertain attempt before making a new request.
                raw=read(raw_path) if raw_path.is_file() else None
                entry=dict(status='uncertain_after_interrupt',usage=(raw or {}).get('usage'),
                           max_tokens=read(sent)['max_tokens'])
                dump(receipt,entry)
            else:
                started = time.monotonic()
                self.pacer.wait()
                if self.authorization_failed.is_set():
                    raise RuntimeError('Ark authorization failed for this run')
                dump(sent,dict(max_tokens=budget))
                try:
                    response = self.client.chat.completions.create(
                        **{k:v for k,v in request.items() if k!='thinking'},
                        max_tokens=budget,extra_body={'thinking':request['thinking']})
                    raw=response.model_dump(mode='json')
                    dump(raw_path,raw)
                    entry=dict(status='received',usage=raw.get('usage'),model=raw.get('model'),
                               finish_reason=raw['choices'][0]['finish_reason'])
                except Exception as exc:
                    entry=dict(status='request_failed',http_status=getattr(exc,'status_code',None),
                               error_type=type(exc).__name__,usage=None)
                    body = getattr(exc, 'body', None)
                    if isinstance(body, dict):
                        detail = body.get('error', body)
                        if isinstance(detail, dict):
                            for key in ('code', 'param', 'message'):
                                value = detail.get(key)
                                if isinstance(value, str):
                                    entry['api_' + key] = value.replace(self.client.api_key, '[redacted]')[:400]
                entry.update(seconds=time.monotonic()-started,max_tokens=budget)
                dump(receipt,entry)
            receipts.append(entry)
            if raw is not None:
                if raw.get('model') != model:
                    reason='model_mismatch'
                    record(reason)
                    break
                if raw['choices'][0]['finish_reason']=='length':
                    reason='truncated'
                    record(reason)
                    budget=retry_budget
                    continue
                try:
                    if raw['choices'][0]['finish_reason']!='stop':
                        raise ValueError('Model reply did not terminate normally')
                    obj=json.loads(raw['choices'][0]['message']['content'])
                    if not isinstance(obj,dict):
                        raise ValueError('One JSON object required')
                    candidates=obj.get('candidates')
                    if not isinstance(candidates,list) or len(candidates)!=count:
                        raise ValueError(f'Expected {count} candidate objects')
                except (ValueError,TypeError) as exc:
                    reason='invalid_envelope'
                    parse_errors=[str(exc)]
                    record(reason, parse_errors)
                    continue
                parse_errors = []
                for idx,item in enumerate(candidates):
                    try:
                        recipes[idx]=validate_item(item)
                    except (KeyError,ValueError,TypeError) as exc:
                        parse_errors.append(f'Candidate {idx+1}: {exc}')
                reason='ok' if all(r is not None for r in recipes) else 'invalid_candidate'
                record(reason, parse_errors)
                if parse_errors and retry_invalid:
                    recipes = [None]*count
                    continue
                break
            status=entry.get('http_status')
            reason='api_failed'
            record(reason, [str(status or entry.get('error_type') or entry['status'])])
            if status in (401, 403):
                self.authorization_failed.set()
                # Credential issues are infrastructure failures. Leave the logical
                # request open so resume with a working key can proceed.
                receipt.rename(receipt.with_name('auth_failed_receipt.json'))
                sent.unlink(missing_ok=True)
                raise RuntimeError(f'Ark authorization failed (HTTP {status})')
            if status==429:
                self.pacer.backoff(30*(attempt+1))
            elif status in (500,502,503,504) or entry.get('error_type') in ('APIConnectionError','APITimeoutError'):
                self.pacer.backoff(5*(attempt+1))
            elif entry['status']!='uncertain_after_interrupt':
                break
        result=dict(identity=identity,status=reason,recipes=recipes,errors=parse_errors,
                    attempts=len(receipts),
                    **({'attempt_diagnostics': attempt_diagnostics} if retry_invalid else {}),
                    seconds=sum(r.get('seconds',0.) for r in receipts),
                    input_tokens=sum((r.get('usage') or {}).get('prompt_tokens') or 0 for r in receipts),
                    output_tokens=sum((r.get('usage') or {}).get('completion_tokens') or 0 for r in receipts),
                    billed_attempts=sum(bool(r.get('usage')) for r in receipts))
        dump(cache,result)
        return result
