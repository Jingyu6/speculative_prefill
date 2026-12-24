import ast
import math
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import List

import torch


def load_selector():
    path = (
        Path(__file__).resolve().parents[1]
        / "speculative_prefill/vllm_patch/worker/look_ahead_spec_worker.py"
    )
    tree = ast.parse(path.read_text())
    worker = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "LookAheadSpecWorker"
    )
    names = {"_token_importance_from_attn_scores", "_get_kept_indices_from_token_importance"}
    methods = [node for node in worker.body if getattr(node, "name", None) in names]
    selector = ast.ClassDef(
        name="Selector", bases=[], keywords=[], body=methods, decorator_list=[]
    )
    scope = {"torch": torch, "List": List, "math": math}
    exec(compile(ast.fix_missing_locations(ast.Module([selector], [])), str(path), "exec"), scope)
    return scope["Selector"]()


class PoolingTests(unittest.TestCase):
    def test_selection_never_exceeds_prompt_length(self):
        for kernel, chunk in [(2, False), (4, True), (3, False), (None, False)]:
            with self.subTest(kernel=kernel, chunk=chunk):
                selector = load_selector()
                selector.spec_config = SimpleNamespace(
                    pool_kernel_size=kernel,
                    keep_kwargs={"percentage": 1.0, "chunk": chunk, "chunk_size": 2},
                )
                scores = [torch.tensor([[[[0.0, 1.0, 2.0, 3.0]]]])]
                importance = selector._token_importance_from_attn_scores(scores)
                indices = selector._get_kept_indices_from_token_importance(importance)
                self.assertEqual(indices[0].tolist(), [0, 1, 2, 3])
