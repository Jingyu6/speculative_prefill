import __future__
import ast
import unittest
from pathlib import Path
from types import SimpleNamespace


def make_worker():
    # Load the actual driver methods without importing the CUDA/vLLM worker.
    path = (
        Path(__file__).resolve().parents[1]
        / "speculative_prefill/vllm_patch/worker/spec_prefill_worker.py"
    )
    worker = next(
        node for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "SpecPrefillWorker"
    )
    worker.bases = []
    worker.body = [
        node for node in worker.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"__init__", "_record_and_update_requests"}
    ]
    namespace = {
        "get_spec_config": lambda: None,
        "AugmentedModelInputForGPUBuilder": object(),
    }
    code = compile(
        ast.Module(body=[worker], type_ignores=[]),
        str(path),
        "exec",
        flags=__future__.annotations.compiler_flag,
    )
    exec(code, namespace)
    return namespace["SpecPrefillWorker"](
        SimpleNamespace(model_runner=SimpleNamespace()), None
    )


def lookahead_method(name):
    path = (
        Path(__file__).resolve().parents[1]
        / "speculative_prefill/vllm_patch/worker/look_ahead_spec_worker.py"
    )
    worker = next(
        node for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "LookAheadSpecWorker"
    )
    method = next(
        node for node in worker.body if getattr(node, "name", None) == name
    )
    namespace = {
        "AugmentedSequenceData": SimpleNamespace(
            from_seqs_and_pos_ids=lambda prompt_token_ids, position_ids, **_: sequence(
                prompt_token_ids, positions=position_ids
            )
        ),
        "torch": SimpleNamespace(LongTensor=lambda values: Tokens(values)),
    }
    exec(compile(
        ast.Module(body=[method], type_ignores=[]), str(path), "exec",
        flags=__future__.annotations.compiler_flag,
    ), namespace)
    return namespace[method.name]


class Tokens(list):
    def __getitem__(self, index):
        if isinstance(index, Tokens):
            return Tokens([self[position] for position in index])
        return super().__getitem__(index)

    def cpu(self):
        return self

    def tolist(self):
        return list(self)


def sequence(prompt, outputs=(), positions=None):
    return SimpleNamespace(
        _prompt_token_ids=prompt, _output_token_ids=outputs, _position_ids=positions,
        get_prompt_len=lambda: len(prompt), get_output_len=lambda: len(outputs),
        get_len=lambda: len(prompt) + len(outputs),
    )


def metadata(request_id, seq_id, prompt_length=None):
    return SimpleNamespace(
        request_id=request_id,
        get_first_seq_id=lambda: seq_id,
        is_prompt=prompt_length is not None,
        seq_data={seq_id: sequence(range(prompt_length or 0))},
    )


class RequestContextTests(unittest.TestCase):
    def setUp(self):
        self.worker = make_worker()

    def process(self, *groups, finished=()):
        request = SimpleNamespace(
            seq_group_metadata_list=groups, finished_requests_ids=finished
        )
        self.assertIs(self.worker._record_and_update_requests(request), request)

    def test_active_requests_keep_independent_compacted_contexts(self):
        self.process(metadata("first", 7, 3), metadata("second", 7, 8))
        first = metadata("first", 7)
        second = metadata("second", 7)
        self.process(first, second)
        self.assertEqual(first.seq_data[7]._context_len, 3)
        self.assertEqual(second.seq_data[7]._context_len, 8)
        self.process(first, second)
        self.assertEqual(first.seq_data[7]._context_len, 4)
        self.assertEqual(second.seq_data[7]._context_len, 9)

    def test_recomputed_context_includes_generated_tokens(self):
        group = metadata("recompute", 1, 3)
        group.seq_data[1] = sequence([11, 12, 13], [21, 22])
        self.process(group)
        decode = metadata("recompute", 1)
        self.process(decode)
        self.assertEqual(decode.seq_data[1]._context_len, 5)

    def test_recomputed_prefill_preserves_sequence_and_new_prefill_still_compacts(self):
        recompute = metadata("recompute", 1, 3)
        previous = sequence([11, 12, 13], [21, 22])
        recompute.seq_data[1] = previous
        fresh = metadata("fresh", 2, 3)
        fresh.seq_data[2] = sequence([31, 32, 33])
        request = SimpleNamespace(
            seq_group_metadata_list=[recompute, fresh], clone=lambda **kwargs: SimpleNamespace(**kwargs)
        )

        result = lookahead_method("_reassemble_execute_model_req")(
            None, request, [Tokens([0, 4]), Tokens([1, 2])]
        )

        self.assertEqual(result.seq_group_metadata_list, [recompute, fresh])
        self.assertIs(recompute.seq_data[1], previous)
        self.assertEqual(fresh.seq_data[2]._prompt_token_ids, [32, 33])
        self.assertEqual(fresh.seq_data[2]._position_ids, [1, 2])

    def test_lookahead_counts_recomputed_tokens_before_appending_the_next_token(self):
        group = metadata("recompute", 1, 3)
        generated = [21, 22]
        computed = []
        seq = sequence([11, 12, 13], generated)
        seq.append_token_id = lambda token, _logprob: generated.append(token)
        seq.get_num_uncomputed_tokens = seq.get_len
        seq.update_num_computed_tokens = computed.append
        group.seq_data[1] = seq
        sample = SimpleNamespace(
            parent_seq_id=1, output_token=23, logprobs={23: SimpleNamespace(logprob=-1.0)}
        )
        output = [SimpleNamespace(samples=[sample])]

        lookahead_method("_append_new_tokens")(None, output, [group], 0)

        self.assertFalse(group.is_prompt)
        self.assertEqual(generated, [21, 22, 23])
        self.assertEqual(computed, [5])

    def test_finish_releases_all_sequence_state_for_only_that_request(self):
        self.process(metadata("done", 1, 3), metadata("active", 2, 8))
        self.process(metadata("done", 3, 4))
        active = metadata("active", 2)
        self.process(active, finished=("done", "unknown", "done"))
        self.assertEqual(active.seq_data[2]._context_len, 8)
        for seq_id in (1, 3):
            with self.subTest(seq_id=seq_id), self.assertRaises(KeyError):
                self.process(metadata("done", seq_id))

    def test_reused_request_id_is_recorded_after_finish_cleanup(self):
        self.process(metadata("reuse", 1, 3))
        self.process(metadata("reuse", 2, 9), finished=("reuse",))
        current = metadata("reuse", 2)
        self.process(current)
        self.assertEqual(current.seq_data[2]._context_len, 9)
        with self.assertRaises(KeyError):
            self.process(metadata("reuse", 1))


if __name__ == "__main__":
    unittest.main()
