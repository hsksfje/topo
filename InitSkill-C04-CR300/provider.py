"""Audited Ark requests with bounded retries and independently paced concurrency."""
from pathlib import Path
from threading import Lock
from urllib.parse import urlparse
import json
import shlex
import time

from fusion import PROMPT, validate
from initskill.methods.report07_complete_v1.common import MODEL, digest, dump, read

BASE = 'https://ark.cn-beijing.volces.com/api/v3'
REVISION = """当前是同一工况的后续生成轮。previous_trials 是先前候选各自独立运行的真实 FE/OC 前缀。
根据柔度下降、30步密度和能量/灵敏度分布提出另一个不同的初态。仍从固定参考图生成新的0步初态。
可以借鉴已有构型和反馈，但不能把30步状态直接作为新初态，不要复述旧方案。"""
BLIND = """一次提出三个不同的融合方案。让它们在参考来源、传力路径或材料分布上存在可区分的结构差异。
三个方案都在任何试算开始前提交。"""
HIDDEN_REVISION = """当前是同一工况的后续生成轮。previous_trials 只含先前候选的配方，本轮不提供试算结果。
根据工况、参考和先前配方生成另一份不同的第0步初态，执行角色提示中适用于无FE前缀的动作。"""
INITIAL_REVISION = """当前是同一工况的后续生成轮。previous_trials 的 initial_fe 是先前候选从各自第0步密度求得的单次真实有限元结果，OC 还未更新。
根据初始柔度、密度及应变能和灵敏度的空间分布诊断传力路径。用固定参考图生成另一份第0步初态。"""


def load_credentials(path):
    auth = {}
    for line in Path(path).read_text(encoding='utf-8-sig').splitlines():
        name, sep, value = line.removeprefix('export ').partition('=')
        if sep and name.strip() in ('MODEL_API_KEY','MODEL_API_BASE_URL'):
            words = shlex.split(value, comments=True)
            if len(words)!=1:
                raise ValueError('Invalid credential field in env file')
            auth[name.strip()] = words[0]
    url = urlparse(auth.get('MODEL_API_BASE_URL',BASE))
    if (not auth.get('MODEL_API_KEY') or url.scheme!='https'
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
    def __init__(self, env_file, interval):
        from openai import DefaultHttpxClient,OpenAI
        key,url = load_credentials(env_file)
        self.client = OpenAI(api_key=key,base_url=url,max_retries=0,timeout=150,
                             http_client=DefaultHttpxClient(follow_redirects=False))
        self.pacer = Pacer(interval)

    def close(self):
        self.client.close()

    def propose(self, case, label, payload, count, previous=(), *, feedback_visible=True,
                initial_only=False):
        revision = INITIAL_REVISION if initial_only else REVISION if feedback_visible else HIDDEN_REVISION
        guidance = PROMPT + ('\n'+BLIND if count==3 else '\n'+revision if previous else '')
        inputs = {**payload,'count':count}
        if previous:
            inputs['previous_trials'] = list(previous)
        return self.request_candidates(
            case, label, inputs, count, guidance,
            lambda item: validate(item, inputs['reference_fields']),
            budget=9000 if count==3 else 7000)

    def request_candidates(self, case, label, inputs, count, guidance, validate_item,
                           *, budget, strict_distinct=False, retry_budget=18000):
        request = dict(model=MODEL,thinking={'type':'enabled'},reasoning_effort='low',
                       temperature=.2,response_format={'type':'json_object'},
                       messages=[dict(role='system',content=guidance),
                                 dict(role='user',content=json.dumps(inputs,ensure_ascii=False,allow_nan=False))])
        folder = case/'requests'/label
        folder.mkdir(parents=True,exist_ok=True)
        identity = digest(request)
        cache = folder/'decision.json'
        if cache.is_file():
            result = read(cache)
            if result['identity']!=identity:
                raise ValueError('Cached request or physics differs')
            return result
        first = folder/'request.json'
        if first.is_file() and read(first)!=request:
            raise ValueError('Request payload changed during resume')
        dump(first,request)
        reason = 'no_valid_reply'
        recipes = [None]*count
        parse_errors = []
        receipts = []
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
                entry.update(seconds=time.monotonic()-started,max_tokens=budget)
                dump(receipt,entry)
            receipts.append(entry)
            if raw is not None:
                if raw.get('model') != MODEL:
                    reason='model_mismatch'
                    break
                if raw['choices'][0]['finish_reason']=='length':
                    reason='truncated'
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
                    if strict_distinct:
                        items = [validate_item(item) for item in candidates]
                        if len(set(items)) != count:
                            raise ValueError('Expected distinct candidates')
                except (ValueError,TypeError) as exc:
                    reason='invalid_envelope'
                    parse_errors=[str(exc)]
                    continue
                if strict_distinct:
                    recipes, reason, parse_errors = items, 'ok', []
                    break
                for idx,item in enumerate(candidates):
                    try:
                        recipes[idx]=validate_item(item)
                    except (ValueError,TypeError) as exc:
                        parse_errors.append(f'Candidate {idx+1}: {exc}')
                reason='ok' if all(r is not None for r in recipes) else 'invalid_candidate'
                break
            status=entry.get('http_status')
            reason='api_failed'
            if status==429:
                self.pacer.backoff(30*(attempt+1))
            elif status in (500,502,503,504) or entry.get('error_type') in ('APIConnectionError','APITimeoutError'):
                self.pacer.backoff(5*(attempt+1))
            elif entry['status']!='uncertain_after_interrupt':
                break
        result=dict(identity=identity,status=reason,recipes=recipes,errors=parse_errors,
                    attempts=len(receipts),
                    seconds=sum(r.get('seconds',0.) for r in receipts),
                    input_tokens=sum((r.get('usage') or {}).get('prompt_tokens') or 0 for r in receipts),
                    output_tokens=sum((r.get('usage') or {}).get('completion_tokens') or 0 for r in receipts),
                    billed_attempts=sum(bool(r.get('usage')) for r in receipts))
        dump(cache,result)
        return result
