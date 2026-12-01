"""Pinned BGE-M3 in CUDA FP32, using the validated CPU loading/length contract."""
import json
import os

# Set before the first CUDA context, including imports by test runners.
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import torch

try:
    from .cpu_bge_m3 import CPUBGEM3, InputTooLongError
    from .common import ROOT
except ImportError:
    from cpu_bge_m3 import CPUBGEM3, InputTooLongError
    from common import ROOT


class GPUBGEM3(CPUBGEM3):
    def __init__(self, *, threads=8):
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is required for TH-RAG GPU encoding; submit to partition 4090 with --gres=gpu:1')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        # CPU loader verifies snapshot files, native CLS/Normalize, instructions,
        # FP32 and the tokenizer limit before transferring the same model to CUDA.
        super().__init__(threads=threads)
        gpu_config = json.loads((ROOT / 'models/bge-m3/embedding_config_gpu.json').read_text())
        for field in ('repo_id', 'revision', 'local_model_path', 'dtype', 'dimension', 'max_seq_length'):
            if gpu_config[field] != self.config[field]:
                raise ValueError(f'CPU/GPU model contract mismatch: {field}')
        self.config = gpu_config
        self.model.to(torch.device('cuda:0')).float().eval()
        if any(p.device.type != 'cuda' or p.dtype != torch.float32 for p in self.model.parameters()):
            raise ValueError('Expected all BGE parameters on CUDA in FP32')

    def runtime_info(self):
        device = torch.cuda.current_device()
        return {'device': str(self.model.device), 'gpu_name': torch.cuda.get_device_name(device),
                'compute_capability': list(torch.cuda.get_device_capability(device)),
                'torch': torch.__version__, 'cuda_build': torch.version.cuda, 'dtype': 'float32',
                'tf32_matmul': torch.backends.cuda.matmul.allow_tf32,
                'tf32_cudnn': torch.backends.cudnn.allow_tf32,
                'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
                'cublas_workspace_config': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
                'attention_implementation': self.model[0].auto_model.config._attn_implementation,
                'batch_size': 1, 'max_seq_length': self.model.max_seq_length,
                'revision': self.config['revision']}
