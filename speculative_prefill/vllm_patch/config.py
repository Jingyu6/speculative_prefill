import json
import os
from dataclasses import asdict, dataclass, fields
from typing import Any, Dict, Optional

import yaml


@dataclass
class SpecConfig:
    keep_strategy: Optional[str] = None
    keep_kwargs: Optional[Dict[str, Any]] = None
    look_ahead_cnt: int = 8
    pool_kernel_size: Optional[int] = None
    ignore_eos: bool = False # for benchmarking only ideally

    @classmethod
    def from_path(cls, config_path: Optional[str] = None):
        if config_path is None:
            return cls()

        with open(config_path, 'r') as f:
            data = yaml.safe_load(f)
        if data is None:
            return cls()
        
        # Get the fields of the dataclass
        field_names = {f.name for f in fields(cls)}
        
        # Check for unused fields in the YAML
        unused_fields = set(data.keys()) - field_names
        if unused_fields:
            raise ValueError(f"Unused fields in YAML: {unused_fields}.")
        
        # Filter out keys that are not fields of the dataclass
        used_data = {k: v for k, v in data.items() if k in field_names}
        
        # Return an instance of the dataclass populated with the filtered data
        return cls(**used_data)
    
    def __post_init__(self):
        if self.keep_kwargs is None:
            self.keep_kwargs = {}
        elif not isinstance(self.keep_kwargs, dict):
            raise ValueError("keep_kwargs must be a mapping.")

        unknown = set(self.keep_kwargs) - {"percentage", "chunk", "chunk_size"}
        if unknown:
            raise ValueError(f"Unknown keep_kwargs keys: {sorted(unknown, key=str)}.")

        percentage = self.keep_kwargs.get("percentage", 1.0)
        if (
            isinstance(percentage, bool)
            or not isinstance(percentage, (int, float))
            or not 0 < percentage <= 1
        ):
            raise ValueError("keep_kwargs percentage must be a number in (0, 1].")
        if not isinstance(self.keep_kwargs.get("chunk", False), bool):
            raise ValueError("keep_kwargs chunk must be a boolean.")
        chunk_size = self.keep_kwargs.get("chunk_size", 32)
        if type(chunk_size) is not int or chunk_size <= 0:
            raise ValueError("keep_kwargs chunk_size must be a positive integer.")

        if self.keep_strategy is None:
            self.keep_strategy = "percentage"
            self.keep_kwargs.setdefault("percentage", 0.5)

        assert self.keep_strategy in ["percentage"]


_SPEC_CONFIG: Optional[SpecConfig] = None

def init_spec_config():
    global _SPEC_CONFIG
    if _SPEC_CONFIG is None:
        _SPEC_CONFIG = SpecConfig.from_path(
            os.environ.get("SPEC_CONFIG_PATH")
        )
        print("\033[92m{}\033[00m".format(
            f"Using spec config:\n{json.dumps(asdict(_SPEC_CONFIG), indent=4)}"))

def get_spec_config() -> SpecConfig:
    global _SPEC_CONFIG
    assert _SPEC_CONFIG is not None
    return _SPEC_CONFIG