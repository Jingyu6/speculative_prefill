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


def metadata(request_id, seq_id, prompt_length=None):
    return SimpleNamespace(
        request_id=request_id,
        get_first_seq_id=lambda: seq_id,
        is_prompt=prompt_length is not None,
        seq_data={seq_id: SimpleNamespace(get_prompt_len=lambda: prompt_length)},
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
