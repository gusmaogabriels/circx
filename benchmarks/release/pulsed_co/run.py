"""Run each numerical engine in a fresh process on the same CPU and common data."""
import argparse
from importlib import import_module, metadata
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent


def pin_logical_cpu():
    if hasattr(os, "sched_getaffinity") and hasattr(os, "sched_setaffinity"):
        cpu_id = min(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {cpu_id})
        return cpu_id
    return None


def peak_rss_mib():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024**2 if sys.platform == "darwin" else 1024)


def save(path, data):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2)+'\n')
    tmp.replace(path)


def solver(name, case, out):
    import numpy as np
    from reference import design
    arm = import_module(name+'_arm')
    with np.load(out/'reference.npz') as archive:
        reference = archive['history']
    records = {}
    z=(np.arange(case['cells'])+.5)*case['length']/case['cells']
    for nt in case['steps']:
        t=np.linspace(0,case['end_time'],nt+1)
        obs=design(case,nt)
        target=reference[::(len(reference)-1)//nt][tuple(obs.T)]
        theta=np.log(case['rates'])
        if name=='circx' and nt in (16,32):
            original=arm.make_runner(case,t,z,obs,target,case['sigma'],newton_iters=14)
            save(out/f'initial-budget-{nt}.json', original.diagnose(theta))
            del original
        runner=arm.make_runner(case,t,z,obs,target,case['sigma'])
        entry={}
        levels=['objective','hessian'] if nt==case['curvature_steps'] else ['objective']
        for level in levels:
            before=time.perf_counter()
            warm=runner(theta,level,audit=True)
            key='forward' if level=='objective' else level
            entry[key+'_warmup_s']=time.perf_counter()-before
            samples=[]
            for _ in range(5):
                w,c=time.perf_counter(),time.process_time()
                result=runner(theta,level)
                samples.append([time.perf_counter()-w,time.process_time()-c])
                for field in result:
                    np.testing.assert_allclose(result[field],warm[field],rtol=1e-8,atol=1e-9)
            entry[key+'_wall_s'],entry[key+'_cpu_s']=np.median(samples,axis=0).tolist()
            entry[key+'_samples_wall_cpu_s']=samples
            entry[key+'_audit']=getattr(runner,'last_diagnostics',None)
        np.savez_compressed(out/f'{name}-{nt}.npz',times=t,indices=obs,target=target,**result)
        entry['peak_rss_mib']=peak_rss_mib()
        records[str(nt)]=entry
        save(out/f'{name}.json',records)
        print(name,nt,entry['forward_wall_s'],flush=True)
        if name=='circx':
            del runner
            import jax
            jax.clear_caches()


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--arm',choices=('reference','circx','discopt','validate'))
    cli.add_argument('--output',type=Path,default=ROOT/'results')
    args=cli.parse_args()
    out=args.output.resolve()
    out.mkdir(exist_ok=True,parents=True)
    case=json.loads((ROOT/'case.json').read_text())
    if args.arm=='reference':
        from reference import prepare
        return prepare(case,out)
    if args.arm=='validate':
        from reference import curvature_check
        return curvature_check(case,out)
    if args.arm:
        return solver(args.arm,case,out)
    logical_cpu = pin_logical_cpu()
    env=dict(os.environ,JAX_ENABLE_X64='1',JAX_PLATFORMS='cpu',JAX_ENABLE_COMPILATION_CACHE='false',
             DISCOPT_NLP_EVAL='tape',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
             RAYON_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
             XLA_FLAGS='--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1')
    versions={name:metadata.version(name) for name in ('circx','jax','jaxlib','discopt','pounce-solver','numpy','scipy')}
    save(out/'versions.json',versions)
    for name in ('reference','discopt','circx','validate'):
        with (out/f'{name}.log').open('w') as log:
            subprocess.run([sys.executable,'-Bu',__file__,'--arm',name,'--output',str(out)],
                           env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    import hashlib
    save(out/'execution.json',dict(host=os.uname().nodename,threads=1,logical_cpu=logical_cpu,versions=versions,
         output_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in sorted(out.iterdir()) if p.suffix in ('.json','.npz') and p.name!='execution.json'}))


if __name__=='__main__':
    main()
