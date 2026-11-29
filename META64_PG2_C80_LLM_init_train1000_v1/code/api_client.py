"""Durable API receipts, bounded transient retries and an unchanged hard call cap."""
import json,time,threading,re,shlex,shutil
from pathlib import Path
from urllib.parse import urlparse
from email.utils import parsedate_to_datetime
from initskill.io import dump,digest
import portable_lock as fcntl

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

class Client:
    MAX_RETRIES=8
    def __init__(self,output,config,env_file=None,backend=None,clock=None,sleep=None):
        self.output=Path(output);self.config=config;self.env_file=env_file;self.backend=backend
        self._backend_lock=threading.Lock();self._ledger_lock=threading.RLock();self._state_lock=threading.Lock()
        self._clock=clock or time.time;self._sleep=sleep or time.sleep;self._next_start=0
        state=self.output/'api_retry_state.json'
        self._cooldown_until=json.loads(state.read_text(encoding='utf-8')).get('cooldown_until',0) if state.exists() else 0

    def budget(self):
        with self._ledger_lock:
            attempts=0;received=0;tokens={'prompt_tokens':0,'completion_tokens':0,'total_tokens':0}
            # Includes archived retries: a retry is never a free or uncounted request.
            for p in (self.output/'requests').rglob('attempt.json'):
                attempts+=1;r=p.parent/'receipt.json'
                if r.exists():
                    receipt=json.loads(r.read_text(encoding='utf-8'));received+=int(receipt['status']=='received');usage=receipt.get('usage') or {}
                    for k in tokens:
                        if type(usage.get(k)) is int:tokens[k]+=usage[k]
            result=dict(attempts=attempts,received=received,max_api_calls=self.config['max_api_calls'],usage=tokens,invoice_queried=False)
            dump(self.output/'budget_status.json',result);return result

    def _check_pause(self):
        if (self.output/'PAUSE_REQUESTED').exists():raise InterruptedError('Pause requested')

    def _wait(self):
        while True:
            self._check_pause()
            with self._state_lock:
                delay=max(self._cooldown_until,self._next_start)-self._clock()
                if delay<=0:
                    self._next_start=self._clock()+self.config.get('request_interval_seconds', 1.0)
                    return
            self._sleep(min(delay,1))

    def _retry_delay(self,error,retries):
        delay=min(900,60*2**min(retries,4))
        headers=getattr(getattr(error,'response',None),'headers',{}) or {}
        value=headers.get('retry-after') or headers.get('Retry-After')
        try:
            requested=float(value)
        except (TypeError,ValueError):
            try:requested=parsedate_to_datetime(value).timestamp()-self._clock()
            except (TypeError,ValueError,OverflowError):requested=0
        return max(delay,requested) if requested>=0 else delay

    def _schedule(self,job_id,delay,reason):
        with self._state_lock:
            self._cooldown_until=max(self._cooldown_until,self._clock()+delay)
            dump(self.output/'api_retry_state.json',dict(status='waiting_to_retry',job_id=job_id,reason=reason,
                 cooldown_until=self._cooldown_until,updated_unix=self._clock()))
        print('API_RETRY_WAIT',job_id,'seconds',round(delay),'reason',reason,flush=True)

    @staticmethod
    def _retryable(receipt,folder):
        if 'retryable' in receipt:return receipt['retryable']
        # Recognize old 429 receipts without deleting or changing them.
        err=folder/'http_error.json'
        code=json.loads(err.read_text(encoding='utf-8')).get('status_code') if err.exists() else None
        return code in (408,409,429) or isinstance(code,int) and code>=500 or receipt.get('error_type') in ('APITimeoutError','APIConnectionError','TimeoutError','ConnectionError')
