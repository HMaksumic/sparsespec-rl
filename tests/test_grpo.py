from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from sparsespec_rl.grpo.rollouts import Generation, HFDenseBackend, Prompt, chat_tokens
from sparsespec_rl.grpo.weights import copy_policy, policy_mapping


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "requires PyTorch and Transformers")
class TestGrpo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        torch.set_num_threads(1)

    def test_fused_qwen_projection_sync_and_prevalidation(self):
        import torch

        tensors = {
            "self_attn.q_proj": torch.arange(16.0).reshape(4, 4),
            "self_attn.k_proj": torch.arange(8.0).reshape(2, 4) + 16,
            "self_attn.v_proj": torch.arange(8.0).reshape(2, 4) + 24,
            "mlp.gate_proj": torch.eye(4),
            "mlp.up_proj": torch.eye(4) * 2,
        }
        source = {f"model.layers.0.{name}.weight": tensor for name, tensor in tensors.items()}
        source["model.embed_tokens.weight"] = torch.ones(8, 4)
        target = {
            "layers.0.self_attn.wqkv.weight": torch.zeros(8, 4),
            "layers.0.mlp.w12.weight": torch.zeros(8, 4),
            "embed_tokens.weight": torch.zeros(8, 4),
            "lm_head.weight": torch.zeros(8, 4),
        }
        bad = source | {"model.layers.0.self_attn.k_proj.weight": torch.zeros(4, 4)}
        with self.assertRaises(ValueError):
            policy_mapping(target, bad, q_rows=4, kv_rows=2)
        self.assertFalse(any(t.any().item() for t in target.values()))
        copy_policy(policy_mapping(target, source, q_rows=4, kv_rows=2))
        torch.testing.assert_close(target["layers.0.self_attn.wqkv.weight"], torch.arange(32.0).reshape(8, 4))
        torch.testing.assert_close(target["layers.0.mlp.w12.weight"],
                                   torch.cat((tensors["mlp.gate_proj"], tensors["mlp.up_proj"])))
        torch.testing.assert_close(target["lm_head.weight"], source["model.embed_tokens.weight"])

    def test_tiny_qwen_generates_grades_and_updates(self):
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import WhitespaceSplit
        from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

        from sparsespec_rl.grpo.train import group_advantages, main, response_logprobs, train_step

        vocab = {"[pad]": 0, "[bos]": 1, "[eos]": 2, "Question": 3, "Answer: 5": 4, "Answer: 6": 5, "[unk]": 6}
        base = Tokenizer(WordLevel(vocab, unk_token="[unk]"))
        base.pre_tokenizer = WhitespaceSplit()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=base, pad_token="[pad]", bos_token="[bos]", eos_token="[eos]",
            unk_token="[unk]", chat_template="{{ bos_token }} {{ messages[0]['content'].split('\\n')[0] }}",
        )
        model = Qwen3ForCausalLM(Qwen3Config(
            vocab_size=len(vocab), hidden_size=32, intermediate_size=48, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=64,
            bos_token_id=1, eos_token_id=2, pad_token_id=0, tie_word_embeddings=False,
        )).eval()
        model.generation_config.do_sample = True
        model.generation_config.top_p = 0.01
        # A scripted tiny policy expressed in actual Qwen weights generates a
        # rewarding and a non-rewarding answer with equal probability.
        with torch.no_grad():
            for name, param in model.named_parameters():
                param.fill_(1 if "norm" in name else 0)
            model.model.embed_tokens.weight[:, :len(vocab)].copy_(torch.eye(len(vocab)))
            model.lm_head.weight[:, 3:6] = -4
            model.lm_head.weight[4:6, 3] = 4
            model.lm_head.weight[2, 4:6] = 4
        with TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "base"
            model.save_pretrained(checkpoint)
            tokenizer.save_pretrained(checkpoint)
            data, output, export = (root / name for name in ("train.jsonl", "run.jsonl", "checkpoint"))
            data.write_text(json.dumps({
                "id": 0, "prompt": [{"role": "user", "content": "Question"}], "ground_truth": "5",
            }) + "\n", encoding="utf-8")
            main(["--backend", "hf", "--device", "cpu", "--model", str(checkpoint),
                  "--data", str(data), "--out", str(output), "--export", str(export),
                  "--steps", "2", "--prompts-per-step", "1", "--group-size", "8", "--max-new-tokens", "4"])
            first, second = map(json.loads, output.read_text(encoding="utf-8").splitlines())
            self.assertTrue(first["updated"])
            self.assertEqual(second["rollout_policy"], first["next_policy"])
            saved_run = json.loads((export / "training_run.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_run["final_policy"], second["next_policy"])
            self.assertTrue((export / "model.safetensors").exists())
        backend = HFDenseBackend(model, tokenizer, "before")
        messages = [{"role": "user", "content": "Question"}]
        examples = [{"prompt_id": "q", "messages": messages, "answer": "5"}]
        args = SimpleNamespace(group_size=8, no_thinking=True, epochs=2, clip_epsilon=0.2,
                               max_grad_norm=1.0, beta=0.0, backend="hf", gradient_checkpointing=False)
        generation = Generation(4, 0.8, seed=123)
        optim = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0)
        saved = model.lm_head.weight.detach().clone()
        before = response_logprobs(model, (1, 3), (4, 2), generation.temperature).detach()
        row = train_step(model, backend, optim, tokenizer, examples, generation, args, "after")
        self.assertTrue(row["updated"])
        self.assertEqual(row["reward_nonconstant_groups"], 1)
        self.assertGreater(row["grad_norm"], 0)
        self.assertGreater(row["reward_mean"], 0)
        self.assertLess(row["reward_mean"], 1)
        self.assertEqual(row["rollout_policy"], "before")
        self.assertEqual(row["next_policy"], "after")
        self.assertFalse(torch.equal(model.lm_head.weight.detach(), saved))
        after = response_logprobs(model, (1, 3), (4, 2), generation.temperature).detach()
        self.assertGreater(after[0].item(), before[0].item())
        prompt = Prompt("q", "next", chat_tokens(tokenizer, messages))
        self.assertEqual(backend.generate([prompt], generation).completions[0].policy_version, "after")
        torch.testing.assert_close(group_advantages(torch.tensor([[0., 1.], [1., 1.]])),
                                   torch.tensor([[-1., 1.], [0., 0.]]))

        # Exercise the actual optimizer/weight-delivery loop through the public
        # inference API twice. The CPU engine scripts answers; scoring and GRPO
        # updates use real tiny Qwen weights.
        from sparsespec_rl.grpo.inference import SharedAPIBackend
        from sparsespec_rl.inference.backend import InferenceBackend, Response

        class RolloutEngine:
            def __init__(self):
                self.updates = []
                self.observed_updates = []

            def generate(self, prompts, max_tokens, temperature, seed):
                self.observed_updates.append(len(self.updates))
                return [Response([4 + i % 2, 2], 'eos') for i in range(len(prompts))], {}

            def validate_weights(self, state):
                self.assert_shape = state['lm_head.weight'].shape

            def load_weights(self, state):
                self.updates.append(state['lm_head.weight'].detach().clone())

        engine = RolloutEngine()
        shared = SharedAPIBackend(InferenceBackend(engine), 'shared-A', 'fixed')
        args.backend = 'fixed'
        for version in ('shared-B', 'shared-C'):
            row = train_step(model, shared, optim, tokenizer, examples, generation, args, version)
            self.assertTrue(row['updated'])
            self.assertEqual(row['next_policy'], version)
        self.assertEqual(engine.observed_updates, [0, 1])
        self.assertEqual(len(engine.updates), 2)
        self.assertFalse(torch.equal(engine.updates[0], engine.updates[1]))

        entered, release, updating = Event(), Event(), Event()
        generate = model.generate

        def delayed_generate(*args, **kwargs):
            entered.set()
            if not release.wait(10):
                raise TimeoutError("test did not release the in-flight rollout")
            return generate(*args, **kwargs)

        def update():
            updating.set()
            backend.update_policy(None, "next-snapshot")

        with patch.object(model, "generate", delayed_generate), ThreadPoolExecutor(2) as workers:
            rollout = workers.submit(backend.generate, [prompt], generation)
            try:
                self.assertTrue(entered.wait(10))
                sync = workers.submit(update)
                self.assertTrue(updating.wait(10))
                self.assertFalse(sync.done())
            finally:
                release.set()
            self.assertEqual(rollout.result(timeout=10).completions[0].policy_version, "after")
            sync.result(timeout=10)
            self.assertEqual(backend.policy_version, "next-snapshot")

    def test_adaptive_calibration_matches_async_window(self):
        from sparsespec_rl.controller.window import WindowModel
        from sparsespec_rl.inference.window_integration import window_controller_factory

        model = WindowModel([0.001, 0.0, 0.0, 0.0], {"s=0.03": 0.7, "s=0.05": 0.8},
                            cycle=8, window=8, num_min_budget=192)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            model.save(path)
            controller = window_controller_factory(path)()
            loaded, config = controller.model, controller.config
            self.assertEqual(loaded.cycle, 8)
            self.assertEqual(config.budgets, (0.03, 0.05))
            with self.assertRaisesRegex(ValueError, "async cycle"):
                window_controller_factory(path, minimum=128)
