"""Common stopping rule and cross-platform CPU helpers, extracted unchanged."""
import os


def converged(history, cfg):
    c = cfg['convergence']; w = c['window']; tail = history[-w:]
    if len(tail) < w or any(r.get('max_design_change') is None for r in tail):
        return False
    previous = history[-w-1]['compliance']
    costs = [previous]+[r['compliance'] for r in tail]
    return (max(r['max_design_change'] for r in tail) <= c['max_design_change']
            and max(r['relative_compliance_change'] for r in tail) <= c['max_relative_compliance_change']
            and (max(costs)-min(costs))/max(abs(costs[-1]), 1e-30) <= c['relative_compliance_span']
            and max(r['residual'] for r in tail) < c['residual_tolerance'])

def available_cpus():
    if hasattr(os,'sched_getaffinity'):return sorted(os.sched_getaffinity(0))
    if os.name=='nt':
        import ctypes
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.GetCurrentProcess.restype=ctypes.c_void_p
        process_mask=ctypes.c_size_t();system_mask=ctypes.c_size_t()
        if kernel.GetProcessAffinityMask(ctypes.c_void_p(kernel.GetCurrentProcess()),ctypes.byref(process_mask),ctypes.byref(system_mask)):
            return [i for i in range(8*ctypes.sizeof(ctypes.c_size_t)) if process_mask.value & (1<<i)]
    return list(range(os.cpu_count() or 1))

def reserve_one_cpu(cpus):
    allowed=cpus[1:] if len(cpus)>1 else cpus
    if hasattr(os,'sched_setaffinity'):os.sched_setaffinity(0,allowed)
    elif os.name=='nt':
        import ctypes
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.GetCurrentProcess.restype=ctypes.c_void_p
        if not kernel.SetProcessAffinityMask(ctypes.c_void_p(kernel.GetCurrentProcess()),ctypes.c_size_t(sum(1<<i for i in allowed))):
            raise OSError(ctypes.get_last_error(),'Cannot reserve one logical CPU')
    return allowed
