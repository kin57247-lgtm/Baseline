"""TimeQA run timing and periodic logging; never log a request body or a credential."""
from .inputs import EXEC
from threading import Event, Thread
from experiments.temporal583.job_progress import JobProgress as BaseProgress


class JobProgress(BaseProgress):
    def __init__(self,run,total,started=None):
        super().__init__(run,run.name,total,started)
        self.stage='初始化'
        self.stop=Event()
        self.set_stage(f'初始化 | 目录 {run} | 日志 {self.path}')
        self.log(self._progress_line(EXEC['protocol_deviation']))
        self.thread=Thread(target=self._heartbeat,daemon=True)
        self.thread.start()

    def _heartbeat(self):
        while not self.stop.wait(30):
            self.log(self._progress_line(self.stage))

    def set_stage(self,stage):
        self.stage=stage
        super().set_stage(stage)

    def retry(self,detail):
        self.log(self._progress_line(self.stage+' | '+detail))

    def finish(self,status,extra=None):
        self.stop.set()
        self.thread.join()
        return super().finish(status,extra)
