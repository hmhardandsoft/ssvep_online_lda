"""Main-process GC controls for matched display-timing experiments."""
import ctypes
import gc
import json
import os
from pathlib import Path
import time


GC_POLICIES = ('default', 'precollect', 'stimulus_paused')


class MainThreadGC:
    def __init__(self, policy):
        if policy not in GC_POLICIES:
            raise ValueError('Unknown main-process GC policy')
        self.policy = policy
        self.initial_enabled = gc.isenabled()
        self.initial_thresholds = gc.get_threshold()
        self.checkpoints = []
        self.next_sample = 0.
        self.memory_reader = self._memory_reader()
        self.checkpoint('run_start', 'waiting', -1)

    @staticmethod
    def _memory_reader():
        # Windows process memory, not system-wide RAM or worker memory.
        if os.name != 'nt':
            return lambda: None
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in (
                    'PeakWorkingSetSize', 'WorkingSetSize', 'QuotaPeakPagedPoolUsage',
                    'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
                    'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage', 'PrivateUsage')]
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        process = kernel.GetCurrentProcess()
        query = ctypes.WinDLL('psapi', use_last_error=True).GetProcessMemoryInfo
        query.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
        query.restype = wintypes.BOOL
        def read():
            counters = Counters()
            counters.cb = ctypes.sizeof(counters)
            if not query(process, ctypes.byref(counters), counters.cb):
                return None
            return dict(working_set_bytes=counters.WorkingSetSize,
                        private_bytes=counters.PrivateUsage)
        return read

    def checkpoint(self, event, stage, frame):
        self.checkpoints.append(dict(event=event, stage=stage, frame=frame,
            time=time.perf_counter(), enabled=gc.isenabled(), counts=gc.get_count(),
            stats=gc.get_stats(), memory=self.memory_reader()))

    def prepare(self, phase, stage, frame):
        """Called only before a start prompt, while no stimulus is displayed."""
        if stage not in ('waiting', 'catchup'):
            raise ValueError('GC preparation requires a non-stimulus stage')
        self.checkpoint(phase+'_prepare_before', stage, frame)
        if self.policy == 'stimulus_paused' or (self.policy == 'precollect' and phase == 'training'):
            started = time.perf_counter()
            collected = gc.collect(2)
            self.checkpoints.append(dict(event='explicit_collection', phase=phase,
                stage=stage, frame=frame, start=started, stop=time.perf_counter(), collected=collected))
        if self.policy == 'stimulus_paused':
            gc.disable()
        self.checkpoint(phase+'_prepare_after', stage, frame)

    def end_stimulus(self, stage, frame):
        # Call after the first blank DRAIN frame has actually been swapped.
        if stage != 'draining':
            raise ValueError('Training GC restore requires a presented draining frame')
        if self.policy == 'stimulus_paused':
            self.restore()
        self.checkpoint('training_stimulus_ended', stage, frame)

    def resume_training(self, presented_stage, frame):
        """Re-enter training from an already swapped blank frame; no collection."""
        if presented_stage != 'draining':
            raise ValueError('Extra training requires a presented draining frame')
        if self.policy == 'stimulus_paused':
            gc.disable()
        self.checkpoint('extra_training_paused', presented_stage, frame)

    def sample(self, now, stage, frame):
        if now >= self.next_sample:
            self.checkpoint('periodic', stage, frame)
            self.next_sample = now+5.

    def restore(self):
        if self.initial_enabled:
            gc.enable()
        else:
            gc.disable()

    def save(self, output):
        self.checkpoint('shutdown_complete', 'ended', -1)
        (Path(output)/'gc_policy.json').write_text(json.dumps(dict(
            policy=self.policy, pid=os.getpid(), initial_enabled=self.initial_enabled,
            initial_thresholds=self.initial_thresholds, restored_enabled=gc.isenabled(),
            memory_scope='main process only; null if unavailable',
            checkpoints=self.checkpoints), indent=2), encoding='utf-8')
