"""Hearth Watcher: local system watchmen for the Hearth.

Deterministic collectors sweep the machine on an interval; anything that
trips a threshold becomes an event with a severity. A small local model
(default: qwen2.5:0.5b on CPU) is asked only when events fire, to write a
one-line explanation and suggested action. Nothing leaves the machine.

Five watchmen:
  machine  - load, RAM, swap, disk, GPU utilization/temperature
  doors    - the Hermes door ports (rook, lyra, spark, ...)
  network  - SSH auth failures from the system log, canary files
  ollama   - is the model server up, which models are resident
  world    - MVW, family room, trainer webapp and other service ports
"""

from .core import DEFAULT_CONFIG, load_config, sweep
from .judge import explain_events

__all__ = ["DEFAULT_CONFIG", "load_config", "sweep", "explain_events"]
