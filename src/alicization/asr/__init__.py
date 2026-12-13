"""Dedicated ASR worker ("ears"): ``transcribe`` / ``phrase`` over the understanding-worker IPC.

See ``internal architecture``. The worker (``alicization.asr.worker``) runs in ``envs/asr``; this package's
``text`` module is dependency-free so the evaluation and the controller side can import it from any env.
"""
