"""Single-stream greedy Qwen-ASR decode. Dynamic encoder + prompt, CUDA graph token loop."""
import logging
import time

import torch
from transformers import StaticCache


class CacheLimit(ValueError):
    pass


class GraphDecoder:
    def __init__(self, asr, context):
        self.net = asr.model.thinker
        self.processor = asr.processor
        self.text = asr._build_text_prompt(context=context, force_language="Chinese")
        self.token = torch.zeros((1, 1), device="cuda", dtype=torch.long)
        self.steps = torch.empty(4, device="cuda", dtype=torch.long)
        self.pos = torch.zeros(1, device="cuda", dtype=torch.long)
        self.limit = 768
        self.indices = torch.arange(self.limit, device="cuda")
        self.cache = StaticCache(config=self.net.model.config, max_cache_len=self.limit)
        self.graph = None
        self.stream = torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())

    def step(self):
        mask = (self.indices <= self.pos)[None, None, None, :]
        h = self.net.model(input_ids=self.token, position_ids=self.pos.view(1, 1),
                           attention_mask=mask, past_key_values=self.cache,
                           cache_position=self.pos, use_cache=True)[0]
        self.token.copy_(self.net.lm_head(h).argmax(-1))
        self.pos.add_(1)

    def __call__(self, waveform):
        return self.decode(waveform, self.text, 160)[0].strip()

    @torch.inference_mode()
    def decode(self, waveform, prompt, budget, cancel=None):
        with torch.cuda.stream(self.stream):
            inputs = self.processor(text=[prompt], audio=[waveform], return_tensors="pt", padding=True)
            inputs = inputs.to(self.net.device).to(self.net.dtype)
            n = inputs["input_ids"].shape[1]
            # A replay writes a complete block even if EOS falls within it.
            if n + max(8, budget + len(self.steps)) >= self.limit:
                raise CacheLimit("audio exceeds static cache")
            self.cache.reset()
            data = self.net(**inputs, use_cache=True, past_key_values=self.cache,
                            cache_position=self.indices[:n])
            first = data.logits[:, -1].argmax(-1)
            if self.graph is None:
                self.pos.fill_(n)
                for _ in range(3):
                    self.step()
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=self.stream):
                    for index in range(len(self.steps)):
                        self.step()
                        self.steps[index].copy_(self.token[0, 0])
            self.pos.fill_(n)
            self.token.copy_(first)
            tokens = [first.item()]
            # Amortize GPU/CPU synchronization across four autoregressive steps.
            stops = (151643, 151645)
            while len(tokens) < budget and tokens[-1] not in stops:
                if cancel is not None and cancel.is_set():
                    break
                self.graph.replay()
                for tok in self.steps.tolist():
                    tokens.append(tok)
                    if tok in stops or len(tokens) == budget:
                        break
            return self.processor.batch_decode([tokens], skip_special_tokens=True,
                                               clean_up_tokenization_spaces=False)[0], len(tokens)


def live_backend(model_dir):
    """Keep Live's ordinary Qwen prompts, language detection and full-length HF fallback."""
    from alicization.asr.backends import AsrOutput, QwenHfBackend, guess_language
    from alicization.asr.text import QWEN_LANG, qwen_language_code
    from qwen_asr.inference.utils import parse_asr_output

    class LiveQwen(QwenHfBackend):
        def __init__(self):
            super().__init__(model_dir, device="cuda:0", dtype="bfloat16")
            try:
                self.decoder = GraphDecoder(self.m, "")
            except Exception as exc:
                logging.warning("ASR eager fallback: %s", type(exc).__name__)
                self.decoder = None

        def _infer(self, audio, lang, max_new_tokens, cancel):
            with self._lock:
                if cancel.is_set():
                    return AsrOutput("", cancelled=True)
                if self.decoder is not None:
                    forced = QWEN_LANG.get(lang)
                    prompt = self.m._build_text_prompt(context="", force_language=forced)
                    budget = int(max_new_tokens) + (0 if forced else 6)
                    start = time.monotonic()
                    try:
                        raw, count = self.decoder.decode(audio, prompt, budget, cancel)
                    except CacheLimit:
                        pass  # long clips use generate(), without truncation
                    except Exception as exc:
                        logging.warning("Disabling ASR graph: %s", type(exc).__name__)
                        self.decoder = None
                    else:
                        name, text = parse_asr_output(raw, user_language=forced)
                        return AsrOutput(text=text.strip(), text_raw=raw, completion_tokens=count,
                                         language=qwen_language_code(name) or guess_language(text),
                                         cancelled=cancel.is_set(), model_ms=(time.monotonic() - start) * 1000)
            return super()._infer(audio, lang, max_new_tokens, cancel)

    return LiveQwen()
