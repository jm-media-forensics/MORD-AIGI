"""Cooperate with the continuing baseline queue without interrupting its jobs."""
import contextlib
import fcntl
import os


@contextlib.contextmanager
def gpu_task():
    if os.environ.get('REVIEWCODE_GPU_LOCK_HELD') == '1':
        yield
        return
    with open('/tmp/reviewcode_gpu_tasks.lock', 'w') as handle:
        print('Waiting for shared review-experiment GPU slot', flush=True)
        fcntl.flock(handle, fcntl.LOCK_EX)
        os.environ['REVIEWCODE_GPU_LOCK_HELD'] = '1'
        try:
            yield
        finally:
            os.environ.pop('REVIEWCODE_GPU_LOCK_HELD', None)
            fcntl.flock(handle, fcntl.LOCK_UN)
