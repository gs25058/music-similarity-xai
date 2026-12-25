"""Constrained decoding with the real Qwen tokenizer; skipped without it."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("lmformatenforcer")
if not Path("models/qwen/tokenizer.json").exists():
    pytest.skip("Qwen tokenizer not downloaded", allow_module_level=True)

from transformers import AutoTokenizer

from src.explain.decoding import PROSE_ALPHABET, build_schema_decoder, build_tokenizer_data
from src.explain.runtime import generation_stop_args

SCHEMA = dict(
    type="object",
    additionalProperties=False,
    required=["ids", "explanation"],
    properties=dict(
        ids=dict(type="array", items=dict(type="string", enum=["F01", "F02"]), minItems=1, maxItems=2),
        explanation=dict(type="string", minLength=1, maxLength=200),
    ),
)


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained("models/qwen", local_files_only=True)


@pytest.fixture(scope="module")
def data(tokenizer):
    return {mode: build_tokenizer_data(tokenizer, mode, False) for mode in ("korean", "none")}


@pytest.fixture
def accepts(tokenizer, data):
    def check(ids, explanation, mode="korean"):
        allowed = build_schema_decoder(data[mode], SCHEMA, mode)
        sequence = tokenizer.encode("test prompt", add_special_tokens=False)
        text = json.dumps(dict(ids=ids, explanation=explanation), ensure_ascii=False)
        for token in tokenizer.encode(text, add_special_tokens=False):
            if token not in allowed(0, torch.tensor(sequence)):
                return False
            sequence.append(token)
        return tokenizer.eos_token_id in allowed(0, torch.tensor(sequence))

    return check


def test_korean_prose_with_numbers_and_punctuation(accepts):
    assert accepts(["F01"], "리듬·화성의 ‘보정’과 “검증” 범위는 0.95입니다.")
    assert accepts(["F01", "F02"], "F01과 F02를 함께 검토해야 합니다.")


def test_unknown_id_is_rejected(accepts):
    assert not accepts(["F99"], "유사합니다.")


def test_characters_outside_the_alphabet(accepts):
    assert not accepts(["F01"], "음악 🎵 기호입니다.")
    assert not accepts(["F01"], "두 곡은 和 로 유사합니다.")
    assert accepts(["F01"], "음악 🎵 기호입니다.", "none")


def test_numeric_prose_filter_covers_partial_utf8_tokens(tokenizer):
    data = build_tokenizer_data(tokenizer)
    allowed = set(data.tokenizer_tree.json_freetext_tokens.lookup_allowed_tokens(0, 400).allowed_tokens)
    permitted = set(PROSE_ALPHABET) - set("0123456789\\")
    assert all(set(text) <= permitted for token, text, _ in data.regular_tokens if token in allowed)


def test_generation_stops_at_the_chat_turn_end(tokenizer):
    stop = generation_stop_args(SimpleNamespace(tokenizer=tokenizer))
    assert stop["eos_token_id"] == tokenizer.convert_tokens_to_ids("<|im_end|>") != stop["pad_token_id"]
