"""Tokenized rollout data and the Hugging Face control backend."""

from dataclasses import dataclass, field
from math import isfinite
from threading import RLock
from time import perf_counter

from ..types import Budget

@dataclass(frozen=True)
class Prompt:
    prompt_id: str
    rollout_id: str
    token_ids: tuple[int, ...]


@dataclass(frozen=True)
class Generation:
    max_new_tokens: int = 64
    temperature: float = 0.0
    draft_length: int = 6
    seed: int = 0

    def __post_init__(self):
        if (self.max_new_tokens < 1 or self.draft_length < 1
                or not isfinite(self.temperature) or self.temperature < 0
                or not 0 <= self.seed < 2**32):
            raise ValueError("invalid generation settings")


@dataclass(frozen=True)
class Completion:
    prompt_id: str
    rollout_id: str
    token_ids: tuple[int, ...]
    finish_reason: str
    policy_version: str

    @property
    def output_length(self):
        return len(self.token_ids)


@dataclass
class Rollouts:
    completions: list[Completion]
    total_seconds: float
    method: Budget
    decisions: tuple[dict, ...] = ()
    metrics: dict = field(default_factory=dict)

    @property
    def token_count(self):
        return sum(result.output_length for result in self.completions)


def chat_tokens(tokenizer, messages, thinking=True):
    return tuple(tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, enable_thinking=thinking,
    ))


def stop_ids(tokenizer, model_eos):
    ids = set(model_eos if isinstance(model_eos, (list, tuple)) else [model_eos])
    vocab = tokenizer.get_vocab()
    ids.update(vocab[token] for token in ("<|im_end|>", "<|endoftext|>") if token in vocab)
    return frozenset(i for i in ids if isinstance(i, int) and i >= 0)


def validate_batch(batch):
    if not batch or any(not p.token_ids or min(p.token_ids) < 0 for p in batch):
        raise ValueError("a rollout batch requires nonempty tokenized prompts")
    if len({p.rollout_id for p in batch}) != len(batch):
        raise ValueError("rollout IDs must be unique within the batch")


def completion(prompt, tokens, eos, generation, version):
    tokens = tuple(tokens[:generation.max_new_tokens])
    for i, token in enumerate(tokens):
        if token in eos:
            return Completion(prompt.prompt_id, prompt.rollout_id, tokens[:i + 1], "eos", version)
    if len(tokens) != generation.max_new_tokens:
        raise RuntimeError(f"rollout {prompt.rollout_id} ended without EOS or its token limit")
    return Completion(prompt.prompt_id, prompt.rollout_id, tokens, "length", version)


def _chunked_logprobs(logits, actions, temperature, chunk_size=128):
    """Selected-token log probabilities without saved full-response FP32 logits.

    Rowwise cross entropy is unchanged. Non-reentrant checkpointing recomputes
    only this deterministic scoring operation during backward, retaining views
    of the original (normally BF16) logits rather than FP32 softmax matrices.
    """
    import torch
    from torch.utils.checkpoint import checkpoint

    def score(chunk, targets):
        scaled = chunk.float()
        if temperature != 1.0:
            scaled = scaled / temperature
        return -torch.nn.functional.cross_entropy(scaled, targets, reduction='none')

    scores = []
    needs_grad = torch.is_grad_enabled() and logits.requires_grad
    for chunk, targets in zip(logits.split(chunk_size), actions.split(chunk_size), strict=True):
        if needs_grad:
            scores.append(checkpoint(score, chunk, targets, use_reentrant=False, preserve_rng_state=False))
        else:
            scores.append(score(chunk, targets))
    return torch.cat(scores)


def response_logprobs(model, prompt, response, temperature, amp=False):
    """Teacher-force committed response tokens under a full-attention HF policy."""
    import torch

    if not prompt or not response or not isfinite(temperature) or temperature <= 0:
        raise ValueError("scoring requires nonempty prompt and response IDs and positive temperature")
    ids = torch.tensor([(*prompt, *response)], device=model.device, dtype=torch.long)
    with torch.autocast(device_type=model.device.type, dtype=torch.bfloat16, enabled=amp):
        logits = model(ids, use_cache=False, logits_to_keep=len(response) + 1).logits[0, :-1]
    actions = ids[0, len(prompt):]
    return _chunked_logprobs(logits, actions, temperature)


class HFDenseBackend:
    """Dense reference and CPU smoke path, using an existing frozen HF model."""

    def __init__(self, model, tokenizer, version):
        self.model = model.eval()
        self.policy_version = version
        self.eos = stop_ids(tokenizer, model.config.eos_token_id)
        self.pad_id = tokenizer.pad_token_id
        if self.pad_id is None:
            self.pad_id = min(self.eos) if self.eos else 0
        self.lock = RLock()
        self.valid_policy = True

    def generate(self, batch, generation):
        import torch
        from transformers import GenerationConfig

        validate_batch(batch)
        with self.lock, torch.inference_mode(), torch.random.fork_rng(
            devices=[self.model.device.index] if self.model.device.type == "cuda" else [],
        ):
            if not self.valid_policy:
                raise RuntimeError("rollout policy is unavailable after a failed update")
            device = self.model.device
            rng = torch.random.default_generator
            rng.manual_seed(generation.seed)
            if device.type == "cuda":
                torch.cuda.default_generators[device.index].manual_seed(generation.seed)
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            width = max(len(p.token_ids) for p in batch)
            if width + generation.max_new_tokens > self.model.config.max_position_embeddings:
                raise ValueError("prompt and response exceed the model context limit")
            ids, masks = [], []
            for prompt in batch:
                length = len(prompt.token_ids)
                ids.append([self.pad_id] * (width - length) + list(prompt.token_ids))
                masks.append([0] * (width - length) + [1] * length)
            settings = GenerationConfig(
                do_sample=generation.temperature > 0, top_k=0 if generation.temperature else 50, top_p=1.0,
                temperature=generation.temperature or 1.0, max_new_tokens=generation.max_new_tokens,
                pad_token_id=self.pad_id, eos_token_id=sorted(self.eos) or None,
                bos_token_id=self.model.config.bos_token_id,
            )
            start = perf_counter()
            output = self.model.generate(
                torch.tensor(ids, device=device), attention_mask=torch.tensor(masks, device=device),
                generation_config=settings, use_model_defaults=False,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = perf_counter() - start
            results = [
                completion(p, sequence[width:], self.eos, generation, self.policy_version)
                for p, sequence in zip(batch, output.tolist(), strict=True)
            ]
            return Rollouts(results, elapsed, "hf")

    def update_policy(self, state, version):
        with self.lock:
            if state is not None:
                current = self.model.state_dict()
                if state.keys() != current.keys() or any(t.shape != current[k].shape for k, t in state.items()):
                    raise ValueError("incompatible HF policy state")
                self.valid_policy = False
                self.model.load_state_dict(state, strict=True)
                if self.model.device.type == "cuda":
                    import torch

                    torch.cuda.synchronize(self.model.device)
            self.policy_version = version
            self.valid_policy = True
