"""Validate the paired ID300 retiming and reproduce the all-case comparison."""
import csv, hashlib, io, json, math, zipfile
import numpy as np
from summarize import P,data

def verified_times():
    package=P.parents[2]/'standalone/C04_ID300_Timing'
    paired={r['case']:r for r in data('paired.csv')}
    with zipfile.ZipFile(P/'ID300_Timing_Results.zip') as z:
        def read(name):
            return z.read('results_full\\'+name).decode('utf-8-sig')
        env=json.loads(read('environment.json'))
        ref=json.loads(read('summary.json'))
        assert env['mode']=='full' and ref['pairs']==len(paired)==300
        assert ref['reference_mismatches']==0
        if package.is_dir():
            for k in ('inputs.npz','manifest.csv','solver.py','inputs.py','run.py'):
                assert hashlib.sha256((package/k).read_bytes()).hexdigest()==env['files'][k]
            manifest=list(csv.DictReader((package/'manifest.csv').open()))
        raw=list(csv.DictReader(io.StringIO(read('results.csv'))))
        assert len(raw)==600
        times={}
        for i in range(300):
            a=json.loads(read(f'pair_{i:03}.json'))
            if i%2:a.reverse()
            f,b=a
            case=f['case']
            assert case==b['case'] and case not in times
            for j,(r,m,prefix) in enumerate([(f,'F','F'),(b,'F + skill','V2')]):
                assert r['method']==m and r['reference_match']
                assert r['seconds']>0 and math.isfinite(r['seconds'])
                assert r['step']==int(paired[case][prefix+'_steps'])==r['FE']-1
                assert r['converged']==bool(int(paired[case][prefix+'_conv']))
                if package.is_dir():
                    x=manifest[2*i+j]
                    for k in ('case','method','field_sha256'):assert x[k]==r[k]
                    for k in ('C0','Cend'):assert math.isclose(r[k],float(x['C0' if k=='C0' else 'reference_Cend']),rel_tol=1e-6)
                row=raw[2*i+(j^i%2)]
                assert all(str(v)==row[k] for k,v in r.items())
            times[case]=(f,b)
    for j,m in enumerate(['F','F + skill']):
        assert sum(v[j]['converged'] for v in times.values())==ref[m]['converged']
        assert math.isclose(np.mean([v[j]['seconds'] for v in times.values()]),ref[m]['mean_all_seconds'])
    return times

if __name__=='__main__':
    pairs=verified_times()
    for case in pairs:
        if case[-6:] in ['030721','030900','030719','030303','030237']:
            print(case,[round(r['seconds'],2) for r in pairs[case]])
    seconds=np.array([[r['seconds'] for r in p] for p in pairs.values()])
    diff=seconds[:,0]-seconds[:,1]
    draws=np.random.default_rng(42).choice(diff,size=(5000,len(diff)))
    print(seconds.mean(axis=0),diff.mean(),100*diff.mean()/seconds[:,0].mean(),np.percentile(draws.mean(axis=1),[2.5,97.5]))
