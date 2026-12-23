import ast
import __future__
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch


def load_query_dump():
    # Load the actual patched forward without importing the CUDA/vLLM worker.
    # The operation under test is ordinary CPU tensor indexing.
    path = (
        Path(__file__).resolve().parents[1]
        / "speculative_prefill/vllm_patch/worker/look_ahead_spec_worker.py"
    )
    module = ast.parse(path.read_text())
    forward = next(
        node for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name == "_forward_with_query_dump"
    )
    namespace = {"torch": torch}
    code = compile(
        ast.Module(body=[forward], type_ignores=[]),
        str(path),
        "exec",
        flags=__future__.annotations.compiler_flag,
    )
    exec(code, namespace)
    return namespace["_forward_with_query_dump"]


class SyntheticAttention:
    q_size = kv_size = 1

    def qkv_proj(self, hidden_states):
        return torch.cat([hidden_states] * 3, dim=-1), None

    def rotary_emb(self, positions, q, k):
        return q, k

    def attn(self, q, k, v, kv_cache, metadata):
        return q

    def o_proj(self, output):
        return output, None


class QueryDumpTests(unittest.TestCase):
    def capture(self, seq_lens, query_lens, num_prefills):
        query_lens = torch.tensor(query_lens)
        count = int(query_lens.sum())
        hidden = torch.arange(count, dtype=torch.float32).reshape(-1, 1)
        metadata = SimpleNamespace(
            num_prefills=num_prefills,
            seq_lens_tensor=torch.tensor(seq_lens),
            query_start_loc=torch.cat(
                (torch.tensor([0]), query_lens.cumsum(0))
            ).to(torch.int32),
        )
        query_buffer = [[]]
        out = load_query_dump()(
            SyntheticAttention(), torch.arange(count), hidden, None, metadata,
            query_buffer, 0,
        )
        torch.testing.assert_close(out, hidden)
        self.assertEqual(len(query_buffer[0]), 1)
        return query_buffer[0][0].flatten().tolist()

    def test_packed_prefill_last_query_per_prompt(self):
        self.assertEqual(self.capture([4, 6], [4, 6], 2), [3.0, 9.0])
        self.assertEqual(self.capture([3, 3, 3], [3, 3, 3], 3), [2.0, 5.0, 8.0])

    def test_prefill_query_lengths_can_be_shorter_than_sequence_lengths(self):
        # Exercise the indexing with vLLM's separate sequence/query lengths.
        # This does not require the worker to support chunked or cached prefill.
        self.assertEqual(self.capture([10, 20], [2, 3], 2), [1.0, 4.0])

    def test_single_prefill(self):
        self.assertEqual(self.capture([4], [4], 1), [3.0])

    def test_decode_keeps_all_queries(self):
        self.assertEqual(self.capture([10, 20], [1, 1], 0), [0.0, 1.0])


if __name__ == "__main__":
    unittest.main()
