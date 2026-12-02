import threading
from queue import Queue, Full, Empty

def put_latest(queue : Queue, item):
    try:
        queue.put_nowait(item)
    except Full:
        try:
            _ = queue.get_nowait()
        except Empty:
            pass
        try:
            queue.put_nowait(item)
        except Full:
            pass


class LatestSlot:
    """Holds only the newest item. put() overwrites, get() takes it out.

    get() waits up to `timeout` seconds for an item (timeout=0: don't wait) and returns None if
    there is none. Unlike put_latest on a Queue(maxsize=1), several threads can put() safely.
    """

    def __init__(self):
        self._cond = threading.Condition()
        self._item = None

    def put(self, item):
        with self._cond:
            self._item = item
            self._cond.notify()

    def get(self, timeout: float | None = None):
        with self._cond:
            if self._item is None:
                self._cond.wait(timeout)
            item, self._item = self._item, None
            return item
