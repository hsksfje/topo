"""Use archived answer text or DeepSeek 4.1 Flash with Low thinking."""
import hashlib
import re
import shlex
from threading import Lock
import time
from urllib.parse import urlparse

from .method import COARSE_GRID_SIZE, decode_reply

MODEL = 'deepseek-v4-1-flash-261017'


def prompt_sha(prompt):
    return hashlib.sha256(prompt.encode()).hexdigest()


def credentials(path):
    values = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        match = re.match(r'^\s*(?:export\s+)?(MODEL_API_KEY|MODEL_API_BASE_URL)\s*=\s*(.*)$', line)
        if match:
            parts = shlex.split(match[2], comments=True)
            if len(parts) != 1:
                raise ValueError('Invalid credential setting')
            values[match[1]] = parts[0]
    if not all(values.get(key) for key in ('MODEL_API_KEY','MODEL_API_BASE_URL')):
        raise ValueError('Set MODEL_API_KEY and MODEL_API_BASE_URL on this device')
    endpoint = urlparse(values['MODEL_API_BASE_URL'])
    if endpoint.scheme != 'https' or endpoint.hostname != 'ark.cn-beijing.volces.com':
        raise ValueError('Expected an https Volcengine Ark endpoint')
    return values


class Pacer:
    """Stagger high-token requests and share a cooldown when Ark rate limits."""
    def __init__(self, interval):
        self.interval = interval
        self.next_start = 0.
        self.lock = Lock()

    def wait(self):
        while True:
            with self.lock:
                now = time.monotonic()
                remaining = self.next_start-now
                if remaining <= 0:
                    self.next_start = now+self.interval
                    return
            time.sleep(min(remaining,5))

    def cooldown(self):
        with self.lock:
            self.next_start = max(self.next_start,time.monotonic()+65)


def validate_reply(reply, prompt, grid_size=64):
    if reply['model'] != MODEL or reply['prompt_sha256'] != prompt_sha(prompt):
        raise ValueError('Stored model reply belongs to a different model or prompt')
    return decode_reply(reply['content'], grid_size)


def request(prompt, settings, pacer, *, teacher=False, record=None, grid_size=64):
    from openai import APIError, DefaultHttpxClient, OpenAI

    if teacher:
        budgets = (16000, 32000)
    elif grid_size == COARSE_GRID_SIZE:
        budgets = (8000, 16000)
    else:
        budgets = (48000, 64000)
    with OpenAI(api_key=settings['MODEL_API_KEY'], base_url=settings['MODEL_API_BASE_URL'],
                max_retries=0, timeout=600, http_client=DefaultHttpxClient(follow_redirects=False)) as client:
        for budget in budgets:
            for attempt in range(3):
                pacer.wait()
                try:
                    response = client.chat.completions.create(
                        model=MODEL, messages=[{'role':'user','content':prompt}], max_tokens=budget,
                        reasoning_effort='low', extra_body={'thinking':{'type':'enabled'}},
                    )
                    break
                except APIError as exc:
                    code = getattr(exc,'status_code',None)
                    if record:
                        record(dict(http_status=code, error_type=type(exc).__name__, max_tokens=budget))
                    if attempt == 2 or code not in (429,500,502,503,504):
                        raise
                    if code == 429:
                        pacer.cooldown()
                    else:
                        time.sleep(3*(attempt+1))
            choice = response.choices[0]
            reply = dict(model=response.model, prompt_sha256=prompt_sha(prompt),
                         requested_effort='low', content=choice.message.content or '',
                         finish_reason=choice.finish_reason, max_tokens=budget,
                         response_id=response.id,
                         usage=response.usage.model_dump() if response.usage is not None else None)
            if record:
                record({key: value for key, value in reply.items() if key != 'content'})
            try:
                if teacher:
                    validate_teacher_reply(reply, prompt)
                else:
                    validate_reply(reply, prompt, grid_size)
            except (ValueError, KeyError):
                continue
            return reply
    if teacher:
        raise ValueError('No valid teacher JSON after the 16k and 32k attempts')
    raise ValueError(f'No valid {grid_size} × {grid_size} grid after attempts with token limits {budgets}')


def validate_teacher_reply(reply, prompt):
    import json

    if reply['model'] != MODEL or reply['prompt_sha256'] != prompt_sha(prompt):
        raise ValueError('Stored teacher reply belongs to a different model or prompt')
    content = reply['content'].strip()
    if content.startswith('```') and content.endswith('```'):
        content = content.split('\n', 1)[-1][:-3].strip()
    value = json.loads(content)
    if not isinstance(value, dict):
        raise ValueError('Expected a JSON object from the teacher')
    return value
