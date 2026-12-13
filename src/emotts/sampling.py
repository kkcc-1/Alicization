"""Frame-by-frame sampling of the Fish S2-Pro dual-AR model, with optional classifier-free guidance on control tags.

Each frame: the slow transformer predicts the semantic token (codebook 0) with top-p / top-k sampling, a repetition
penalty and repetition-aware sampling (RAS); the fast transformer then predicts the residual codebooks (argmax by
default). With guidance, the slow transformer also runs on the prompt without the guided tags (its own KV cache) and
the semantic token is sampled from l_c + w (l_c - l_u).
"""
import torch


def repetition_mask(history, size):
    valid = history >= 0
    return (torch.nn.functional.one_hot(history.clamp_min(0), size).bool() & valid[..., None]).any(-2)


def draw(logp):
    """One sample per row of a log-distribution (exponential race, equivalent to a categorical draw)."""
    return (logp.exp() / torch.empty_like(logp).exponential_()).argmax(-1, keepdim=True)


def sampling_distribution(logits, repeated=None, ras_repeated=None, temperature=.8, top_p=.8, top_k=30):
    """Log-probabilities of Fish's sampler: repetition penalty 1.1 on recent tokens, nucleus cut-off before temperature,
    top-k 30. With `ras_repeated`, a draw that repeats one of the last 10 tokens is replaced by an independent
    T = 1 / p = .9 draw (RAS); the returned distribution is the exact marginal of that two-draw procedure."""
    values = logits.float()
    if repeated is not None:
        values = torch.where(repeated, torch.where(values < 0, values * 1.1, values / 1.1), values)

    def truncated(temp, p):
        sorted_values, indices = values.sort(descending=True, dim=-1)
        remove = sorted_values.softmax(-1).cumsum(-1) > p
        remove = remove | (torch.arange(values.shape[-1], device=values.device) >= top_k)
        remove[..., 0] = False
        lp = (sorted_values.masked_fill(remove, -torch.inf) / temp).log_softmax(-1)
        return torch.full_like(lp, -torch.inf).scatter(-1, indices, lp)

    normal = truncated(temperature, top_p)
    if ras_repeated is None:
        return normal
    high = truncated(1., .9)
    repeat_mass = (normal.exp() * ras_repeated).sum(-1, keepdim=True)
    return (normal.exp() * (~ras_repeated) + repeat_mass * high.exp()).log()


@torch.no_grad()
def generate_frames(model, prompt, max_frames, fast_argmax=True, uncond=None, weight=0.0, uncond_caches=None):
    """Yield codec frames without resetting sampling or KV state; return whether EOS was reached.

    Closing the iterator restores the main KV caches, including during CFG or cancellation.
    """
    device = next(model.parameters()).device
    eos = model.tokenizer.get_token_id("<|im_end|>")
    support = torch.cat((torch.arange(model.config.semantic_begin_id, model.config.semantic_end_id + 1, device=device),
                         torch.tensor([eos], device=device)))
    residual = getattr(model, "residual_codebook_size", model.config.codebook_size)
    main = [layer.attention.kv_cache for layer in model.layers]

    def use(caches):
        for layer, cache in zip(model.layers, caches):
            layer.attention.kv_cache = cache

    prompt = prompt.to(device)
    history = torch.full((1, 16), -1, device=device, dtype=torch.long)
    xc, pc = prompt[None], torch.arange(prompt.shape[-1], device=device)
    if uncond is not None:
        uncond = uncond.to(device)
        xu, pu = uncond[None], torch.arange(uncond.shape[-1], device=device)
    try:
        for i in range(max_frames):
            if uncond is not None:
                use(uncond_caches)
                lu = model.forward_generate(xu, pu).logits[:, -1, support].float()
                use(main)
            value = model.forward_generate(xc, pc)
            logits = value.logits[:, -1, support].float()
            if uncond is not None:
                logits = logits + weight * (logits - lu)
            slow = draw(sampling_distribution(logits, repetition_mask(history, len(support)),
                                              repetition_mask(history[:, -10:], len(support))))
            model.forward_generate_fast(value.hidden_states[:, -1:], torch.zeros(1, device=device, dtype=torch.long))
            q = slow.clamp_max(model.config.codebook_size - 1)
            codes = [support[slow], q]
            for k in range(1, model.config.num_codebooks):
                fl = model.forward_generate_fast(model.fast_embeddings(q),
                                                 torch.full((1,), k, device=device, dtype=torch.long))[:, -1][..., :residual]
                q = fl.argmax(-1, keepdim=True) if fast_argmax else draw(sampling_distribution(fl))
                codes.append(q)
            token = torch.cat(codes, dim=1).T.clone()
            if int(token[0, 0]) == eos:
                return True
            history = torch.cat((history[:, 1:], token[1:2]), dim=1)
            xc = token[None]
            pc = torch.tensor([prompt.shape[-1] + i], device=device)
            if uncond is not None:
                xu = token[None]
                pu = torch.tensor([uncond.shape[-1] + i], device=device)
            yield token[1:]
    finally:
        use(main)
    return False


@torch.no_grad()
def generate(model, prompt, max_frames, fast_argmax=True, uncond=None, weight=0.0, uncond_caches=None):
    """Collect the same frame iterator for the original non-streaming API."""
    frames = generate_frames(model, prompt, max_frames, fast_argmax, uncond, weight, uncond_caches)
    tokens = []
    try:
        while True:
            try:
                tokens.append(next(frames))
            except StopIteration as end:
                natural_eos = end.value
                break
    finally:
        frames.close()
    if not tokens:
        return torch.empty(model.config.num_codebooks, 0, dtype=torch.long), natural_eos
    return torch.cat(tokens, dim=1).cpu(), natural_eos
