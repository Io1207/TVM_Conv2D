"""A MetaSchedule runner that measures candidates in the current process.

MetaSchedule's default LocalRunner times every candidate in a subprocess pool
(PopenPool). On some setups (seen on macOS / Apple Silicon) that worker
segfaults. This runner calls the same measurement code directly, without a
subprocess. Trade-off: a candidate that crashes takes the tuner down with it,
and there is no per-candidate timeout.
"""

from tvm.s_tir.meta_schedule.runner import EvaluatorConfig, PyRunner
from tvm.s_tir.meta_schedule.runner.local_runner import LocalRunnerFuture, _worker_func
from tvm.ir.utils import derived_object


@derived_object
class InProcessRunner(PyRunner):
    def __init__(self, evaluator_config: EvaluatorConfig | None = None, alloc_repeat: int = 1):
        super().__init__()
        self.evaluator_config = EvaluatorConfig._normalized(evaluator_config)
        self.alloc_repeat = alloc_repeat

    def run(self, runner_inputs):
        futures = []
        for inp in runner_inputs:
            try:
                res = _worker_func(
                    None, None, None, self.evaluator_config, self.alloc_repeat,
                    str(inp.artifact_path), str(inp.device_type),
                    tuple(a.as_json() for a in inp.args_info),
                )
                futures.append(LocalRunnerFuture(res=res))
            except Exception as e:  # noqa: BLE001
                futures.append(LocalRunnerFuture(error_message=f"InProcessRunner: {e}"))
        return futures
