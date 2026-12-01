"""Read-only allocated-GPU diagnosis; no models or external requests."""
import ctypes
import json
import os
from pathlib import Path
import subprocess

for cmd in (['hostname'], ['nvidia-smi'],
            ['nvidia-smi','--query-gpu=index,uuid,name,driver_version,compute_mode','--format=csv'],
            ['ls','-l','/dev/nvidia0','/dev/nvidiactl','/dev/nvidia-uvm','/dev/nvidia-uvm-tools']):
    result=subprocess.run(cmd,capture_output=True,text=True)
    print('COMMAND',cmd,'EXIT',result.returncode,flush=True)
    print(result.stdout+result.stderr,flush=True)
print('CUDA_ENV',json.dumps({k:os.environ.get(k) for k in
    ['CUDA_VISIBLE_DEVICES','SLURM_JOB_GPUS','SLURM_STEP_GPUS','CUDA_DEVICE_ORDER','LD_LIBRARY_PATH']},ensure_ascii=False),flush=True)
print('DRIVER_VERSION',Path('/proc/driver/nvidia/version').read_text() if Path('/proc/driver/nvidia/version').exists() else 'MISSING',flush=True)
try:
    lib=ctypes.CDLL('libcuda.so.1')
    status=lib.cuInit(0)
    error=ctypes.c_char_p()
    lib.cuGetErrorString(status,ctypes.byref(error))
    print('CU_INIT',status,error.value.decode() if error.value else '',flush=True)
except Exception as error:
    print('CU_INIT_EXCEPTION',repr(error),flush=True)
import torch
print('TORCH',torch.__version__,'CUDA_BUILD',torch.version.cuda,'AVAILABLE',torch.cuda.is_available(),'COUNT',torch.cuda.device_count(),flush=True)
try:
    x=torch.ones(1,device='cuda')
    print('CUDA_TENSOR',x.item(),flush=True)
except Exception as error:
    print('CUDA_TENSOR_EXCEPTION',repr(error),flush=True)
