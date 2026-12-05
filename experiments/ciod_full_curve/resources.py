"""Keep this single-GPU run's serving measurements free of other GPU jobs."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import threading
import time


GPU0 = 'GPU-9986735a-3e68-d1bd-5998-9634ef24341e'


def gpu_processes():
    output = subprocess.check_output([
        'nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory',
        '--format=csv,noheader,nounits'], text=True)
    return [dict(zip(('gpu', 'pid', 'memory_mib'), (part.strip() for part in line.split(','))))
            for line in output.splitlines() if line.strip()]


class QuietServing:
    def __init__(self, root):
        self.path = Path(root) / 'resource_checks.jsonl'

    @contextmanager
    def __call__(self, phase):
        if phase != 'serving':
            yield
            return
        if os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
            raise ValueError('Serving is assigned to physical GPU0.')
        self.check('before_serving', engine_closed=True)
        stopped, failures = threading.Event(), []

        def sample():
            while not stopped.wait(10):
                try:
                    self.check('during_serving', engine_closed=False)
                except Exception as error:
                    failures.append(error)
                    return

        monitor = threading.Thread(target=sample, daemon=True)
        monitor.start()
        try:
            yield
        finally:
            stopped.set()
            monitor.join()
            # The native engine may still be finishing worker shutdown. GPU1
            # must remain idle; all worker identities are retained for audit.
            self.check('after_serving', engine_closed=False)
            if failures:
                raise failures[0]

    def check(self, label, *, engine_closed):
        rows = gpu_processes()
        with self.path.open('a') as stream:
            stream.write(json.dumps({'epoch': time.time(), 'phase': label,
                                     'processes': rows}) + '\n')
        foreign = [row for row in rows if row['gpu'] != GPU0
                   or (engine_closed and int(row['pid']) != os.getpid())]
        if foreign:
            raise RuntimeError(f'Other GPU work prevents an uncontended serving measurement: {foreign}')

    def share(self):
        # Only one trajectory exists; no cooperative multi-trial lease is needed.
        pass
