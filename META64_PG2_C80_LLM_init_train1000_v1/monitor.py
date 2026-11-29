import argparse
import json
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=ROOT/'outputs/train1000_500_run01');p.add_argument('--once',action='store_true');p.add_argument('--interval',type=int,default=10);a=p.parse_args()
while True:
    f=a.output/'progress.json'
    if f.exists():
        try:
            r=json.loads(f.read_text());print(time.strftime('%H:%M:%S'),r['status'],'numeric',str(r['terminal'])+'/'+str(r['planned']),r['counts'],'parents',str(r['prepared_parents'])+'/'+str(r['expected_parents']),'generation',r['generation_status'],'CPU workers',r['workers'],flush=True)
            print('active',[(x['task_id'],x['method'],x['step']) for x in r['active']],flush=True)
        except (OSError,ValueError) as e:print('Waiting for progress',type(e).__name__,flush=True)
    else:print('Waiting for',f,flush=True)
    f=a.output/'budget_status.json'
    if f.exists():
        try:
            b=json.loads(f.read_text());print('API attempts',b['attempts'],'received',b['received'],'hard cap',b['max_api_calls'],flush=True)
        except (OSError,ValueError):pass
    if a.once:break
    time.sleep(max(1,a.interval))
