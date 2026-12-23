"""Utilities for parsing CICEVSE2024 into PyTorch Geometric graphs."""

from importlib import import_module

__all__ = [
    "CANONICAL_CLASS_NAMES",
    "CANONICAL_CLASS_TO_ID",
    "CICEVSEHeteroGraphParser",
    "CICEVSEParserConfig",
    "canonical_attack_class",
    "prepare_heterodata_for_export",
]


def __getattr__(name: str):
    """Keep the public imports without loading the standalone CLI twice under -m."""
    if name not in __all__:
        raise AttributeError(name)
    return getattr(import_module(".cicevse_to_heterodata", __name__), name)
