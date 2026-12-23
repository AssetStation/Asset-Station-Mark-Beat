# -*- mode: python ; coding: utf-8 -*-
import sys
import os
from PyInstaller.utils.hooks import collect_all

block_cipher = None

datas = []
binaries = []
hiddenimports = [
    'numpy',
    'onnxruntime',
]

# Collect only onnxruntime runtime libs/data (skip scipy/quantization bloat)
try:
    ort_datas, ort_binaries, ort_hidden = collect_all('onnxruntime')
    datas += [d for d in ort_datas if 'quantization' not in d[0].lower() and 'transformers' not in d[0].lower()]
    binaries += ort_binaries
    hiddenimports += [h for h in ort_hidden if not h.startswith('onnxruntime.quantization') and not h.startswith('onnxruntime.transformers')]
except Exception as e:
    print(f"Hook note for onnxruntime: {e}")

hiddenimports = sorted(list(set(hiddenimports)))

script_path = os.path.abspath('engine/beat_engine.py')
if not os.path.exists(script_path):
    script_path = os.path.abspath('beat_engine.py')

a = Analysis(
    [script_path],
    pathex=['.', 'engine'],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        'scipy',
        'tkinter',
        'matplotlib',
        'torch',
        'torchvision',
        'torchaudio',
        'cv2',
        'PIL',
        'librosa',
        'soundfile',
        'tokenizers',
        'notebook',
        'IPython',
        'pytest',
        'pygments',
        'numba',
        'llvmlite',
        'pandas',
        'sympy',
        'onnx',
        'onnxruntime.quantization',
        'onnxruntime.transformers',
        'setuptools',
        'pkg_resources',
        'cryptography',
        'pythonnet',
        'clr',
        'clr_loader',
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

# Strip heavy CUDA / TensorRT / TBB DLLs that bloat the binary
cuda_bloat = [
    'cublas', 'cufft', 'curand', 'cusolver', 'cusparse', 'cudnn', 'nvrtc',
    'onnxruntime_providers_cuda', 'onnxruntime_providers_tensorrt',
    'torch\\lib', 'torch/lib', 'tbb',
]
a.binaries = [
    (dest, src, kind) for dest, src, kind in a.binaries
    if not any(pat in dest.lower() or pat in src.lower() for pat in cuda_bloat)
]

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

output_name = os.environ.get('EXE_NAME', 'beat_engine')
target_arch = os.environ.get('TARGET_ARCH', None)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name=output_name,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=target_arch,
    codesign_identity=None,
    entitlements_file=None,
)
