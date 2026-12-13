"""Dedicated ASR worker ("ears"): ``transcribe`` / ``phrase`` over the understanding-worker IPC.

The worker (``alicization.asr.worker``) runs as a dedicated process; this package's
``text`` module is dependency-free so the evaluation and the controller side can import it from any env.
"""
