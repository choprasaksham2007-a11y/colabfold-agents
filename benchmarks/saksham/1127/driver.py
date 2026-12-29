"""Minimal local NVRTC and CUDA Driver wrappers for isolated array benchmarks."""
import ctypes as c
import os
import subprocess
from importlib.metadata import distribution
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DLL = Path(distribution('nvidia-cuda-nvrtc-cu12').locate_file('nvidia/cuda_nvrtc/bin')).resolve()
os.environ['CUDA_CACHE_PATH'] = str(ROOT/'compiler-cache')
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
_dll_guard = os.add_dll_directory(str(DLL))
cuda = c.WinDLL(str(Path(os.environ['SystemRoot'])/'System32'/'nvcuda.dll'))
_builtins = c.WinDLL(str(DLL/'nvrtc-builtins64_128.dll'))
rtc = c.WinDLL(str(DLL/'nvrtc64_120_0.dll'))
p, size, u64, i, ref = c.c_void_p, c.c_size_t, c.c_uint64, c.c_int, c.byref


def guard(max_temp=78, min_free=1300):
    status = (c.c_ubyte * 12)()
    if not c.windll.kernel32.GetSystemPowerStatus(ref(status)) or status[0] != 1:
        raise RuntimeError('External power is required for this measurement')
    info = subprocess.check_output([str(Path(os.environ['SystemRoot'])/'System32'/'nvidia-smi.exe'), '--id=0',
            '--query-gpu=temperature.gpu,memory.free,utilization.gpu',
            '--format=csv,noheader,nounits'], text=True, timeout=10)
    temp, free, usage = map(float, info.strip().split(','))
    if temp >= max_temp or free < min_free:
        raise RuntimeError(f'Paused GPU work at {temp} C with {free} MiB free')
    return f'{temp} C, {free} MiB free, initial utilization {usage}%'


def ck(code, operation='CUDA'):
    if code:
        name = c.c_char_p()
        cuda.cuGetErrorString(code, ref(name))
        raise RuntimeError((operation, code, name.value))


def compile_code(code, arch, binary=False, options=()):
    prg = p()
    src = code.encode('utf-8')
    ret = rtc.nvrtcCreateProgram(ref(prg), src, b'isolated.cu', 0, None, None)
    if ret:
        raise RuntimeError('NVRTC creation error', ret)
    try:
        opts = ['--std=c++17', '--gpu-architecture='+arch, *options]
        args = (c.c_char_p * len(opts))(*(opt.encode('utf8') for opt in opts))
        result = rtc.nvrtcCompileProgram(prg, len(opts), args)
        n = size()
        rtc.nvrtcGetProgramLogSize(prg, ref(n))
        log = c.create_string_buffer(n.value)
        rtc.nvrtcGetProgramLog(prg, log)
        if result:
            raise RuntimeError('NVRTC compilation error', result, log.value.decode('utf8','replace'))
        kind = 'CUBIN' if binary else 'PTX'
        if getattr(rtc,'nvrtcGet'+kind+'Size')(prg, ref(n)):
            raise RuntimeError(f'Cannot read {kind} length')
        blob = c.create_string_buffer(n.value)
        if getattr(rtc,'nvrtcGet'+kind)(prg, blob):
            raise RuntimeError(f'Cannot read {kind} binary')
        return blob.raw, log.value.decode('utf8','replace')
    finally:
        rtc.nvrtcDestroyProgram(ref(prg))


class GPU:
    def __init__(self, code, options=()):
        print('Startup', guard(), flush=True)
        self.held=[]
        self.device=i()
        self.ctx=p()
        self.module=p()
        self.start,self.stop=p(),p()
        self.stream=p()
        ck(cuda.cuInit(0))
        ck(cuda.cuDeviceGet(ref(self.device), 0))
        major,minor=i(),i()
        ck(cuda.cuDeviceGetAttribute(ref(major),75,self.device))
        ck(cuda.cuDeviceGetAttribute(ref(minor),76,self.device))
        self.arch='sm_'+str(major.value)+str(minor.value)
        print('Device',self.arch,flush=True)
        image, self.log=compile_code(code,self.arch,True,options)
        ck(cuda.cuDevicePrimaryCtxRetain(ref(self.ctx),self.device))
        ck(cuda.cuCtxSetCurrent(self.ctx))
        ck(cuda.cuModuleLoadData(ref(self.module), image))
        ck(cuda.cuStreamCreate(ref(self.stream),0))
        ck(cuda.cuEventCreate(ref(self.start),0))
        ck(cuda.cuEventCreate(ref(self.stop),0))

    def function(self, name):
        handle=p()
        ck(cuda.cuModuleGetFunction(ref(handle), self.module, name.encode('ascii')),name)
        return handle

    def alloc(self, n):
        buf=u64()
        ck(cuda.cuMemAlloc_v2(ref(buf),size(n)))
        self.held.append(buf)
        return buf.value

    def send(self, ptr, a):
        assert a.flags.c_contiguous
        ck(cuda.cuMemcpyHtoD_v2(u64(ptr),p(a.ctypes.data),size(a.nbytes)))

    def get(self, a, ptr):
        assert a.flags.c_contiguous
        self.sync()
        ck(cuda.cuMemcpyDtoH_v2(p(a.ctypes.data),u64(ptr),size(a.nbytes)))

    def make_launch(self, name, grid, block, params, shared=0):
        func = self.function(name)
        args=(p * len(params))(*(c.addressof(v) for v in params))
        invocation = (func,*grid,*block,shared,self.stream,args,None)
        def run(keep=params):
            ck(cuda.cuLaunchKernel(*invocation),name)
        return run

    def sync(self):
        ck(cuda.cuStreamSynchronize(self.stream))

    def timing(self, run, repeat):
        us=c.c_float()
        ck(cuda.cuEventRecord(self.start,self.stream))
        for _ in range(repeat):
            run()
        ck(cuda.cuEventRecord(self.stop,self.stream))
        ck(cuda.cuEventSynchronize(self.stop))
        ck(cuda.cuEventElapsedTime(ref(us),self.start,self.stop))
        return us.value * 1000 / repeat

    def clear(self):
        self.sync()
        while self.held:
            ck(cuda.cuMemFree_v2(self.held.pop()))

    def close(self):
        self.clear()
        for ev in (self.start,self.stop):
            ck(cuda.cuEventDestroy_v2(ev))
        ck(cuda.cuStreamDestroy_v2(self.stream))
        ck(cuda.cuModuleUnload(self.module))
        ck(cuda.cuDevicePrimaryCtxRelease_v2(self.device))
