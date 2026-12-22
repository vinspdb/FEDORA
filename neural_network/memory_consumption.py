import os
import time
import pickle
import threading
import pynvml

class GPUMemoryMonitor:

    def __init__(self, device_index=0, interval_s=0.05):
        self.device_index = device_index
        self.interval_s = interval_s
        self._peak_bytes = 0
        self._stop_event = threading.Event()
        self._thread = None
        self._pid = os.getpid()

    def _sample_loop(self):
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
        while not self._stop_event.is_set():
            try:
                procs = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
                used = sum(p.usedGpuMemory for p in procs if p.pid == self._pid and p.usedGpuMemory)
                if used > self._peak_bytes:
                    self._peak_bytes = used
            except pynvml.NVMLError:
                pass
            time.sleep(self.interval_s)
        pynvml.nvmlShutdown()

    def __enter__(self):
        self._peak_bytes = 0
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._stop_event.set()
        self._thread.join(timeout=2)

    @property
    def peak_mb(self):
        return self._peak_bytes / (1024 ** 2)