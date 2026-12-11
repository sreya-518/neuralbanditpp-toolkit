"""Windows single-process benchmark of the two capped committee implementations.

Runs each implementation in a fresh Python process, loads the same data, and
compiles/loads Numba before timing. Working-set sampling includes the Python
runtime, dataset, Numba and the algorithm, not just the model arrays.
"""
import argparse
import ctypes
from ctypes import wintypes
import csv
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import numpy as np


class ProcessMemoryCounters(ctypes.Structure):
    _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD),
        ('PeakWorkingSetSize',ctypes.c_size_t),('WorkingSetSize',ctypes.c_size_t),
        ('QuotaPeakPagedPoolUsage',ctypes.c_size_t),('QuotaPagedPoolUsage',ctypes.c_size_t),
        ('QuotaPeakNonPagedPoolUsage',ctypes.c_size_t),('QuotaNonPagedPoolUsage',ctypes.c_size_t),
        ('PagefileUsage',ctypes.c_size_t),('PeakPagefileUsage',ctypes.c_size_t)]


def worker(method, rounds):
    from model import shared_run
    from independent_cap import neural_run
    from nonlinear_model import nonlinear_run
    with np.load('../reproduce/data/covertype.npz') as data:
        x=data['x'];y=data['y']
    sizes=np.array([h for h in (1,5,25,50,100) for r in (.01,.1,1.)],dtype=np.int64)
    rates=np.array([r for h in (1,5,25,50,100) for r in (.01,.1,1.)])
    streams=[]
    for seed in range(13,18):
        rng=np.random.default_rng(seed)
        order=rng.permutation(len(y)).astype(np.int64)
        streams.append((seed,order,int(rng.integers(len(y)))))
    # Count actual padded arrays in the two implementations, including inactive slots.
    k=7;m=len(sizes);h=int(sizes.max());d=x.shape[1]
    if method=='nonlinear2':
        weights=[np.empty((m,h,d),np.float64),np.empty((m,k,8,h),np.float64),
                 np.empty((m,k,8),np.float64)]
        algorithm=None
    elif method=='shared2':
        weights=[np.empty((m,h,d),np.float64),np.empty((m,k,h),np.float64)]
        algorithm=shared_run
    else:
        weights=[np.empty((m,k,h,d),np.float64),np.empty((m,k,h),np.float64)]
        algorithm=neural_run
    padded_bytes=sum(w.nbytes for w in weights)
    del weights
    seed,order,start=streams[0]
    if method=='nonlinear2':
        nonlinear_run(x,y,order,start,10,sizes,rates,seed,.005,.1,0,100.,8)
    else:
        algorithm(x,y,order,start,10,sizes,rates,2,seed,.005,.1,0,100.)
    print('READY',flush=True)
    sys.stdin.readline()
    elapsed=[]
    for seed,order,start in streams:
        before=time.perf_counter()
        if method=='nonlinear2':
            result=nonlinear_run(x,y,order,start,rounds,sizes,rates,seed,.005,.1,0,100.,8)
        else:
            result=algorithm(x,y,order,start,rounds,sizes,rates,2,seed,.005,.1,0,100.)
        elapsed.append(time.perf_counter()-before)
        del result
    print(json.dumps({'method':method,'rounds':rounds,'seeds':list(range(13,18)),
        'seconds':elapsed,'padded_weight_bytes':padded_bytes,'feature_matrix_bytes':x.nbytes,
        'numpy':np.__version__,'cpu':platform.processor(),'python':platform.python_version()}),flush=True)


def sample_memory(handle):
    counters=ProcessMemoryCounters();counters.cb=ctypes.sizeof(counters)
    get_info=ctypes.windll.psapi.GetProcessMemoryInfo
    get_info.argtypes=[wintypes.HANDLE,ctypes.POINTER(ProcessMemoryCounters),wintypes.DWORD]
    get_info.restype=wintypes.BOOL
    ok=get_info(handle,ctypes.byref(counters),counters.cb)
    if not ok:raise OSError('GetProcessMemoryInfo failed')
    return int(counters.WorkingSetSize)


def parent(rounds,out,reverse,include_nonlinear):
    if os.name!='nt':raise RuntimeError('Process memory sampling currently requires Windows')
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
    kernel.OpenProcess.restype=wintypes.HANDLE
    kernel.CloseHandle.argtypes=[wintypes.HANDLE]
    rows=[]
    methods=['independent2','shared2']
    if include_nonlinear:methods.append('nonlinear2')
    if reverse:methods.reverse()
    for method in methods:
        print(f'Benchmarking {method}',flush=True)
        proc=subprocess.Popen([sys.executable,__file__,'--worker',method,'--rounds',str(rounds)],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1,env=os.environ.copy())
        if proc.stdout.readline().strip()!='READY':raise RuntimeError(f'{method} failed before warmup')
        handle=kernel.OpenProcess(0x1000|0x0010,False,proc.pid)
        if not handle:raise ctypes.WinError(ctypes.get_last_error())
        baseline=sample_memory(handle);peak=baseline
        proc.stdin.write('\n');proc.stdin.flush()
        while proc.poll() is None:
            try:peak=max(peak,sample_memory(handle))
            except OSError:
                if proc.poll() is None:raise
            time.sleep(.02)
        kernel.CloseHandle(handle)
        output=proc.stdout.read()
        if proc.returncode:raise RuntimeError(f'{method} failed: {output}')
        row=json.loads(output.strip().splitlines()[-1])
        row['warmed_working_set_bytes']=baseline
        row['sampled_peak_working_set_bytes']=peak
        row['sampled_peak_increase_bytes']=max(0,peak-baseline)
        row['seconds_mean']=float(np.mean(row['seconds']))
        row['seconds_sd']=float(np.std(row['seconds'],ddof=1))
        rows.append(row)
        print(json.dumps(row),flush=True)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    (out/'resources.json').write_text(json.dumps(rows,indent=2))
    with (out/'resources.csv').open('w',newline='') as f:
        fields=['method','rounds','seconds_mean','seconds_sd','padded_weight_bytes',
                'warmed_working_set_bytes','sampled_peak_working_set_bytes','sampled_peak_increase_bytes']
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--worker',choices=['independent2','shared2','nonlinear2'])
    p.add_argument('--rounds',type=int,default=200000)
    p.add_argument('--output',default='results/resource-benchmark')
    p.add_argument('--reverse',action='store_true',help='Run shared model first.')
    p.add_argument('--include-nonlinear',action='store_true',help='Also benchmark the eight-neuron head.')
    a=p.parse_args()
    if a.rounds<=0:p.error('rounds must be positive')
    if a.worker:worker(a.worker,a.rounds)
    else:parent(a.rounds,a.output,a.reverse,a.include_nonlinear)
