"""Audited Ark requests with bounded retries and independently paced concurrency."""
from pathlib import Path
from threading import Lock
from urllib.parse import urlparse
import json
import shlex
import time


from common import MODEL, digest, dump, read

BASE = 'https://ark.cn-beijing.volces.com/api/v3'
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

