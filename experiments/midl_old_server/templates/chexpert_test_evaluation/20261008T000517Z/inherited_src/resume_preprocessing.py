"""Resume only the five-image no-model comparison after library discovery failure."""
import ctypes.util,ctypes,time,os
from runtime import *
from prepare import preprocessing_check

def main():
    guard();start=time.monotonic();cpu=time.process_time()
    # The installed CUDA-enabled torch imports cuda.pathfinder even for CPU tensors.
    # Resolve its libdl dependency directly; avoid find_library spawning gcc/ldconfig.
    lib=ctypes.CDLL('libdl.so.2')
    original=ctypes.util.find_library
    def local_library(name):
        if name=='dl':return 'libdl.so.2'
        raise RuntimeError('unapproved library probe '+name)
    ctypes.util.find_library=local_library
    try:preprocessing_check()
    finally:ctypes.util.find_library=original
    write('evidence/preprocessing_recovery.json',{'status':'PASS','utc':utc(),'wall_seconds':time.monotonic()-start,'cpu_seconds':time.process_time()-cpu,'initial_failure':'torch CPU import -> cuda.pathfinder -> ctypes find_library attempted outside-R temp; blocked by write guard before any forward','resolution':'process-local libdl soname resolution; original decoder/normalise unchanged; no subprocess, no install, no shared environment change','GPU_context_created':False,'models_loaded':0})
if __name__=='__main__':main()
