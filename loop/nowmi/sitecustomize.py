"""Loaded at start-up by every Python process the loop launches (common.train_env puts this folder on PYTHONPATH).

Python 3.13's platform module asks the Windows WMI service for the OS version and CPU type, and torch, numpy and
the anthropic SDK all call platform at import. When the WMI service hangs (it did on 2026-11-17 after a low-memory
episode), every such import waits with it: pilots stalled ~40 minutes per evaluation and round 2's training never
started. Blocking the _wmi module makes platform use its fallbacks (sys.getwindowsversion() and environment
variables), which give the same answers without WMI.
"""
import sys

sys.modules.setdefault("_wmi", None)
