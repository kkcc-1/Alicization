"""Load the released model on top of Fish S2-Pro and synthesise Japanese speech with tags.

  tts = EmotionTTS("model", base_model="/path/to/fishaudio-s2-pro")
  wave, sr, info = tts.synthesize("[happy]やっと会えたね。[sad]でも、もう行かなきゃ。",
                                  reference_audio="voice.wav", reference_text="voice.wav の書き起こし", output="out.wav")
"""
import json
import re
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .lora import install_adapter, load_adapter, merge_lora
from .prompt import EMOTION_TAGS, encode_prompt
from .sampling import generate_frames
from .steer import Steering, level_alpha, load_vectors, validate_levels

EMOTIONS = ("none", "neutral", *EMOTION_TAGS)          # neutral = no tag (the model reads untagged lines as neutral)
TAG_RE = re.compile(r"\[([^\]]*)\]")
CONTROL_TAGS = ("cry", "laugh", "sigh", "whisper")     # tags that classifier-free guidance can strengthen
CONTROL_RE = re.compile(r"\[(" + "|".join(CONTROL_TAGS) + r")\]")
LINE_EMOTION_RE = re.compile(r"^\s*\[(" + "|".join(EMOTION_TAGS.values()) + r")\]")

# Reading annotation 水神[すいじん]: a kana bracket right after the word it reads. The word is the run of kanji right
# before the bracket. config.json "ruby" says what the model gets: "kana" = the reading replaces word and bracket.
KANA_RE = re.compile(r"[ぁ-ゖァ-ヶー]+")
RUBY_RE = re.compile(r"([㐀-䶿一-鿿豈-﫿々]*)\[([ぁ-ゖァ-ヶー]+)\]")


def resolve_intensity(cfg, line, emotion, intensity):
    """Shared CLI/API validation: zero is a no-op; nonzero steering needs one explicit whole-line emotion."""
    alpha = level_alpha(cfg, emotion, intensity)
    if alpha == 0.0:
        return alpha
    if any(tag in EMOTION_TAGS.values() for tag in TAG_RE.findall(line)):
        raise ValueError("nonzero intensity needs --emotion / emotion= with no inline emotion tags or transitions")
    if CONTROL_RE.search(line):
        raise ValueError("intensity together with [laugh] [sigh] [cry] [whisper] is not supported in this version")
    return alpha


def rewrite_ruby(text, form):
    """(text the model gets, number of annotated words) under config "ruby" form `form` (None = no rewriting)."""
    if form is None:
        return text, 0
    if form != "kana":
        raise ValueError(f"config.json ruby: {form!r} is not supported (only 'kana')")
    count = len(RUBY_RE.findall(text))
    return RUBY_RE.sub(lambda m: m.group(2), text), count


class EmotionTTS:
    def __init__(self, model_dir, base_model, device="cuda", base_only=False):
        from safetensors.torch import load_file
        from fish_speech.models.text2semantic.inference import load_codec_model
        from fish_speech.models.text2semantic.llama import BaseTransformer

        self.dir = Path(model_dir) if model_dir is not None else None
        self.device = torch.device(device)
        self.base_only = bool(base_only)
        if self.base_only:
            self.cfg = {
                "model_context": 4096,
                "residual_codebook_size": 1024,
                "max_frames": 400,
                "tags": [],
                "guidance": {},
                "ruby": None,
                "intensity": None,
            }
        else:
            if self.dir is None:
                raise ValueError("model_dir is required unless base_only=True")
            self.cfg = json.loads((self.dir / "config.json").read_text(encoding="utf-8"))
        self.tags = tuple(self.cfg["tags"])
        self.guidance = {str(t): float(w) for t, w in (self.cfg.get("guidance") or {}).items()}
        bad = [t for t, w in self.guidance.items() if t not in CONTROL_TAGS or not w >= 0]
        if bad:
            raise ValueError(f"config.json guidance: {bad} are not control tags {list(CONTROL_TAGS)} with a weight >= 0")
        self.ruby = self.cfg.get("ruby")
        rewrite_ruby("", self.ruby)
        self.intensity = self.cfg.get("intensity")
        validate_levels(self.intensity, EMOTION_TAGS)
        base = Path(base_model)
        if not (base / "config.json").exists():
            raise FileNotFoundError(f"Fish S2-Pro base model not found at {base}")

        # Base weights are bf16; the model runs in float32 (the precision the fine-tuning used).
        self.model = BaseTransformer.from_pretrained(str(base), load_weights=True, max_length=self.cfg["model_context"])
        self.model = self.model.to(self.device, torch.bfloat16).eval()
        self.model.residual_codebook_size = self.cfg["residual_codebook_size"]
        self.model.float()
        if not self.base_only:
            lora = self.cfg["lora"]
            merge_lora(self.model, load_file(str(self.dir / lora["file"])), lora["rank"], lora["alpha"])
            adapter = self.cfg["adapter"]
            install_adapter(self.model, adapter["rank"], adapter["alpha"], tuple(adapter["streams"]))
            load_adapter(self.model, load_file(str(self.dir / adapter["file"])))
        with torch.device(self.device):
            self.model.setup_caches(1, self.model.config.max_seq_len, dtype=next(self.model.parameters()).dtype)
        self._float32_fast_stream()
        self.model._cache_setup_done = True
        self.codec = load_codec_model(base / "codec.pth", self.device, torch.bfloat16).requires_grad_(False)
        self.sample_rate = self.codec.sample_rate
        self._reference_cache, self._uncond_caches = {}, None
        # Emotion intensity (config.json "intensity": file, layers, act_norm, levels): direction vectors, see steer.py.
        self._steer = None
        if self.intensity is not None and not self.base_only:
            vectors = load_vectors(self.dir / self.intensity["file"], self.intensity["layers"], self.intensity["act_norm"],
                                   list(self.intensity["levels"]))
            self._steer = Steering(self.model, vectors, self.intensity["layers"])

    def intensity_alpha(self, line, emotion, intensity):
        """alpha for `intensity` (a level name or a float) on a built line, after checking the combination is supported:
        a whole-line emotion with levels, no transition and no event / whisper tag (those are rejected, not ignored)."""
        return resolve_intensity(self.intensity, line, emotion, intensity)

    def _float32_fast_stream(self):
        """The fast (residual codebook) transformer runs in float32, inputs included."""
        import types
        from fish_speech.models.text2semantic.llama import DualARTransformer

        for name in ("fast_embeddings", "fast_layers", "fast_norm", "fast_output"):
            getattr(self.model, name).float()

        def fast_generate_fp32(model, x, input_pos=None):
            return DualARTransformer.forward_generate_fast(model, x.float(), input_pos)

        self.model.forward_generate_fast = types.MethodType(fast_generate_fp32, self.model)

    # ---------------------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def reference_codes(self, audio_path):
        """S2 codec codes of a reference clip (cached per file)."""
        from fish_speech.models.text2semantic.inference import encode_audio
        key = str(Path(audio_path).resolve())
        if key not in self._reference_cache:
            codes = encode_audio(key, self.codec, self.device).cpu()
            if codes.ndim != 2 or codes.shape[0] != self.model.config.num_codebooks:
                raise ValueError(f"Unexpected codec output for {audio_path}: {tuple(codes.shape)}")
            self._reference_cache[key] = codes
        return self._reference_cache[key]

    def build_text(self, text, emotion=None):
        """(line given to the model, whole-line emotion) after the reading rewrite and the tag check."""
        text, _ = rewrite_ruby(text.strip(), self.ruby)
        if "<|" in text or text.count("[") != text.count("]"):
            raise ValueError("Use [tag] syntax only, with balanced brackets")
        unknown = [t for t in TAG_RE.findall(text) if t not in self.tags]
        if unknown:
            hint = " (readings go right after kanji, in kana: 水神[すいじん])" if any(KANA_RE.search(t) for t in unknown) else ""
            raise ValueError(f"Unknown tag(s) {unknown}; this model knows {list(self.tags)}{hint}")
        emotion = emotion or "none"
        if emotion not in EMOTIONS:
            raise ValueError(f"emotion must be one of {list(EMOTIONS)}, not {emotion!r}")
        if emotion in ("none", "neutral") or LINE_EMOTION_RE.match(text):   # "[happy]A[sad]B" carries its own tags
            return text, None
        return text, emotion

    def guidance_for(self, line, guidance=None):
        """(w, line without the guided tags) for classifier-free guidance, or (0.0, None) for plain sampling.
        guidance=None uses config.json "guidance" ({"whisper": 1.5}: only [whisper] is guided by default; the largest
        weight wins when a line has several guided tags). A number guides every control tag of the line; 0 = off."""
        if guidance is None:
            guided = sorted({t for t in CONTROL_RE.findall(line) if self.guidance.get(t, 0) > 0})
            if not guided:
                return 0.0, None
            strip = re.compile(r"\[(" + "|".join(map(re.escape, guided)) + r")\]")
            return max(self.guidance[t] for t in guided), strip.sub("", line)
        if guidance > 0 and CONTROL_RE.search(line):
            return float(guidance), CONTROL_RE.sub("", line)
        return 0.0, None

    @torch.no_grad()
    def synthesize(self, text, emotion=None, reference_audio=None, reference_text=None, output=None, seed=0,
                   max_frames=None, guidance=None, fast_argmax=True, intensity=None):
        """Japanese text -> (waveform float32, sample rate, info).

        emotion: none / neutral / joy / anger / sadness / surprise for the whole line; or write [happy] [angry] [sad]
        [surprised] in the text ("[happy]A[sad]B" = a mid-line transition). Events [laugh] [sigh] [cry] go where they
        should sound; [whisper] whispers the line. Readings: 水神[すいじん].
        reference_audio + reference_text (its transcript): the voice to clone; without them the voice is random.
        guidance: None = config default ([whisper] at 1.5), a number = that weight on every event tag, 0 = off.
        intensity: None / "default" / 0 = as tagged; "weakest" / "weak" / "strong" = a configured preset.
        A finite float or numeric string is used directly within [weakest, strong] (inclusive), otherwise rejected.
        Nonzero alpha requires an explicit whole-line emotion without inline emotion or event tags.
        max_frames: length limit in codec frames (~21.5 per second; default 400 = about 18 s)."""
        for wave, sample_rate, info in self.synthesize_stream(
            text, emotion, reference_audio, reference_text, seed, max_frames, guidance, fast_argmax, intensity,
            chunk_frames=0,
):
            pass
        info = {key: value for key, value in info.items() if key != "complete"}
        if output:
            Path(output).parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(output), wave, sample_rate, subtype="PCM_16")
        return wave, sample_rate, info

    @torch.no_grad()
    def synthesize_stream(self, text, emotion=None, reference_audio=None, reference_text=None, seed=0,
                          max_frames=None, guidance=None, fast_argmax=True, intensity=None, chunk_frames=20):
        """Yield cumulative audio and metadata while one continuous utterance is generated.

        Each decode retains the entire codec history. Consumers play only the new suffix and keep the final
        full waveform for download. ``complete`` distinguishes an intermediate update from EOS/length-limit.
        ``chunk_frames=0`` performs one final decode for the original batch API.
        """
        from fish_speech.models.text2semantic.inference import decode_to_audio
        if isinstance(chunk_frames, bool) or not isinstance(chunk_frames, int) or chunk_frames < 0:
            raise ValueError("chunk_frames must be a nonnegative integer")
        if (reference_audio is None) != (reference_text is None):
            raise ValueError("reference_audio and reference_text go together")
        _, n_ruby = rewrite_ruby(text.strip(), self.ruby)
        line, emotion = self.build_text(text, emotion)
        alpha = self.intensity_alpha(line, emotion, intensity)
        codes = self.reference_codes(reference_audio) if reference_audio else None
        prompt = encode_prompt(self.model, line, emotion, reference_text, codes)
        max_frames = max_frames or self.cfg["max_frames"]
        if prompt.shape[-1] + max_frames > self.model.config.max_seq_len:
            raise ValueError("Prompt plus max_frames exceeds the model context; shorten the text or the reference")
        w, uncond_line = self.guidance_for(line, guidance)
        torch.manual_seed(seed)
        info = {"prompt_text": line, "emotion": emotion, "guidance": w, "ruby_spans": n_ruby,
                "intensity": None if intensity is None else {"level": intensity, "alpha": alpha}}
        tokens, frames = [], None

        def decode():
            # The codec clamps its input in place. Never let it mutate sampling history.
            codes = torch.cat(tokens, dim=1).clone()
            wave = decode_to_audio(codes.to(self.device), self.codec).float().cpu().numpy()
            if not np.isfinite(wave).all():
                raise FloatingPointError("Codec produced non-finite audio")
            return wave

        if alpha != 0.0:
            self._steer.set(emotion, alpha)
        try:
            if w > 0:
                uncond = encode_prompt(self.model, uncond_line, emotion, reference_text, codes)
                frames = generate_frames(self.model, prompt, max_frames, fast_argmax, uncond, w, self._uncond_kv())
            else:
                frames = generate_frames(self.model, prompt, max_frames, fast_argmax)
            while True:
                try:
                    tokens.append(next(frames))
                except StopIteration as end:
                    natural_eos = end.value
                    break
                if chunk_frames and len(tokens) % chunk_frames == 0:
                    yield decode(), self.sample_rate, {**info, "frames": len(tokens),
                                                       "natural_eos": False, "complete": False}
        finally:
            if frames is not None:
                frames.close()
            if self._steer is not None:
                self._steer.clear()
        wave = decode() if tokens else np.zeros(int(self.sample_rate * .4), dtype=np.float32)
        yield wave, self.sample_rate, {**info, "frames": len(tokens), "natural_eos": natural_eos, "complete": True}

    def _uncond_kv(self):
        """A second set of slow-transformer KV caches for the guidance branch (allocated on first use)."""
        if self._uncond_caches is None:
            from fish_speech.models.text2semantic.llama import KVCache
            main = [layer.attention.kv_cache for layer in self.model.layers]
            self._uncond_caches = [KVCache(c.k_cache.shape[0], c.k_cache.shape[2], c.k_cache.shape[1], c.k_cache.shape[3],
                                           dtype=c.k_cache.dtype).to(c.k_cache.device) for c in main]
        return self._uncond_caches
