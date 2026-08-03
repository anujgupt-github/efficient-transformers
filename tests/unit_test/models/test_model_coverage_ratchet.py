# -----------------------------------------------------------------------------
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
#
# -----------------------------------------------------------------------------
"""Coverage ratchet for model wrappers under ``QEfficient/transformers/models``.

A new model directory that no test refers to is invisible to CI. The quickcheck
suite parametrizes over hardcoded model dictionaries, so an unregistered wrapper
contributes zero test cases and the pull request still reports green. That green
mark reads as "validated" when none of the new wrapper's code ran at all.

This module closes the gap without demanding retroactive coverage. Directories
that were already uncovered when the ratchet landed are listed in
``LEGACY_UNCOVERED_MODEL_DIRS`` and stay allowed; anything added later must be
referenced by a test.

A directory counts as referenced when either signal holds:

* a ``QEff*`` class defined in its ``modeling_*.py`` appears in ``tests/``, or
* its directory name appears in ``tests/`` as a complete quoted string, which is
  how the quickcheck dictionaries key their ``model_type`` entries.

Both signals are exact-token, not substring. Substring matching cannot work
here: ``gemma`` occurs inside ``gemma3``, and ``clip`` occurs inside
``fp16_clip_transform``, which is a dtype clamp unrelated to the CLIP wrapper.

The ratchet asserts only that *something* exercises the model, not that a
particular coverage tier does. Which tier fits an architecture is a reviewer
judgement, and encoding it here would turn a useful signal into a checkbox
contributors satisfy mechanically. The point is to make a wholly untested
wrapper impossible to merge unnoticed.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
MODELS_DIR = REPO_ROOT / "QEfficient" / "transformers" / "models"
TESTS_DIR = REPO_ROOT / "tests"

QEFF_CLASS_PATTERN = re.compile(r"^class (QEff\w+)", re.MULTILINE)
IDENTIFIER_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
QUOTED_SNAKE_CASE_PATTERN = re.compile(r"""["']([a-z0-9_]+)["']""")

# Model directories that predate this ratchet and that no test refers to yet.
# This is a bug list, not a policy: remove entries as coverage is added. Adding
# an entry means a new wrapper shipped untested, which is what the ratchet exists
# to prevent -- add a test instead.
LEGACY_UNCOVERED_MODEL_DIRS = frozenset(
    {
        "bert",
        "clip",
        "deepseek_v3",
        "grok_1",
        "internvl",
        "llava_next",
        "mistral3",
        "mllama",
        "molmo",
        "wav2vec2",
    }
)


def _model_dirs() -> set[str]:
    """Return model wrapper package names, ignoring caches and stray files."""
    return {
        entry.name
        for entry in MODELS_DIR.iterdir()
        if entry.is_dir() and entry.name != "__pycache__" and (entry / "__init__.py").exists()
    }


def _qeff_classes(model_dir: str) -> set[str]:
    """Return the ``QEff*`` classes a model directory defines."""
    classes: set[str] = set()
    for path in (MODELS_DIR / model_dir).glob("modeling_*.py"):
        classes.update(QEFF_CLASS_PATTERN.findall(path.read_text(encoding="utf-8", errors="ignore")))
    return classes


def _test_corpus() -> str:
    """Return the concatenated test sources, excluding this file.

    This module names every waived directory in ``LEGACY_UNCOVERED_MODEL_DIRS``,
    so including it would make each waived entry look covered by its own waiver.
    """
    chunks = []
    for path in sorted(TESTS_DIR.rglob("*.py")):
        if "__pycache__" in path.parts or path.name == Path(__file__).name:
            continue
        chunks.append(path.read_text(encoding="utf-8", errors="ignore"))
    return "\n".join(chunks)


def _referenced_model_dirs() -> set[str]:
    """Return model directories that some test refers to, by either signal."""
    corpus = _test_corpus()
    identifiers = set(IDENTIFIER_PATTERN.findall(corpus))
    quoted = set(QUOTED_SNAKE_CASE_PATTERN.findall(corpus))
    return {name for name in _model_dirs() if name in quoted or (_qeff_classes(name) & identifiers)}


def test_new_model_directories_are_referenced_by_a_test():
    """A model wrapper added after this ratchet must be referenced by a test."""
    unreferenced = _model_dirs() - _referenced_model_dirs() - LEGACY_UNCOVERED_MODEL_DIRS
    assert not unreferenced, (
        "No test under tests/ refers to these model directories, so CI runs none of their "
        "code and reports green whether or not they work: "
        f"{sorted(unreferenced)}.\n\n"
        "Register the model in tests/unit_test/models/test_model_quickcheck.py -- "
        "CAUSAL_RUNTIME_MODEL_IDS for a causal LM with CPU parity, VLM_EXPORT_MODEL_IDS for a "
        "vision-language export smoke test -- or add a test that instantiates its QEff "
        "wrapper classes.\n\n"
        "Do not silence this by extending LEGACY_UNCOVERED_MODEL_DIRS: that list records "
        "pre-existing gaps and must only shrink."
    )


def test_legacy_uncovered_entries_still_exist():
    """Every waiver must name a real directory.

    A waiver left behind after a rename or deletion would silently excuse a
    future model that reuses the name.
    """
    stale = LEGACY_UNCOVERED_MODEL_DIRS - _model_dirs()
    assert not stale, (
        f"LEGACY_UNCOVERED_MODEL_DIRS names directories that no longer exist: {sorted(stale)}. "
        "Remove them so a future model reusing the name is not excused."
    )


def test_legacy_uncovered_entries_are_still_uncovered():
    """Force the ratchet to tighten as coverage lands.

    A waiver kept after its model gains coverage is indistinguishable from one
    that is still needed, so the list would stop reflecting real gaps.
    """
    now_referenced = sorted(LEGACY_UNCOVERED_MODEL_DIRS & _referenced_model_dirs())
    assert not now_referenced, (
        f"Tests now refer to these waived directories: {now_referenced}. "
        "Remove them from LEGACY_UNCOVERED_MODEL_DIRS so the list keeps showing real gaps."
    )
