"""Flow Matching for Generative Modeling (Lipman et al., ICLR 2023) in Jittor."""

import signal
import sys

import jittor as jt  # noqa: F401

# On macOS (Darwin), Jittor's SIGCHLD handler can misinterpret normal child exits (si_code=0, si_status=0)
# during JIT operator compilation as OOM worker crashes. Resetting SIGCHLD to default fixes it cleanly.
if sys.platform == "darwin":
    signal.signal(signal.SIGCHLD, signal.SIG_DFL)
