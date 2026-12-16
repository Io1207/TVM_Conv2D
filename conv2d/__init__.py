import os

# TVM's CPU thread pool size is read once, at runtime start-up. Set it before
# tvm is imported, otherwise it may default to a single thread.
os.environ.setdefault("TVM_NUM_THREADS", str(os.cpu_count() or 1))

from .kernel import ConvShape, make_conv2d
from .reference import conv2d_ref
from .harness import build, verify, benchmark

__all__ = ["ConvShape", "make_conv2d", "conv2d_ref", "build", "verify", "benchmark"]
