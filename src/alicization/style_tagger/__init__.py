"""Learned multilingual style tagger (kkcc-x/Alice-Style-Tagger): plain dialogue text -> Alice-TTS controls.

Predicts clause-level emotion {neutral, joy, anger, sadness, surprise}, intensity {none, low, medium, high},
and paralinguistic events {laugh, sigh, cry}. See model.py (multi-head encoder & HF loader) and infer.py.
"""
