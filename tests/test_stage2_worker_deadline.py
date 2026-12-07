import io
import threading
import time
import unittest
from benchmarks.stage2_worker import input_lines


class WorkerDeadlineTests(unittest.TestCase):
    def test_eof_preserves_all_received_lines(self):
        self.assertEqual(list(input_lines(time.perf_counter()+1,io.StringIO("a\nb\n"))),["a\n","b\n"])

    def test_idle_input_returns_at_deadline_without_forced_process_exit(self):
        release=threading.Event()
        def stalled():
            release.wait(1)
            yield "late\n"
        begin=time.perf_counter()
        try:
            self.assertEqual(list(input_lines(begin+.03,stalled())),[])
            self.assertLess(time.perf_counter()-begin,.5)
        finally:
            release.set()


if __name__=="__main__":unittest.main()
