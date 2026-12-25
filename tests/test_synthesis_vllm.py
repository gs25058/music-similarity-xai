import re
import string

import pytest

from scripts.explain.synthesis_vllm import PROSE, with_alphabet


def test_alphabet_matches_the_transformers_decoder_without_foreign_letters():
    decoding = pytest.importorskip("src.explain.decoding")
    one = re.compile(PROSE)
    assert {chr(i) for i in range(0x10000) if one.fullmatch(chr(i))} == set(decoding.PROSE_ALPHABET) - set('"\\_') - (
        set(string.ascii_letters) - set("AB")
    )


def test_length_limits_move_into_the_pattern_and_enums_stay():
    schema = dict(
        type="object",
        properties=dict(a=dict(type="string", minLength=1, maxLength=3), b=dict(type="string", enum=["F01"])),
    )
    out = with_alphabet(schema)["properties"]
    assert out["b"] == dict(type="string", enum=["F01"])
    assert re.fullmatch(out["a"]["pattern"], "가나다") and not re.fullmatch(out["a"]["pattern"], "가나다라")
    assert not re.fullmatch(out["a"]["pattern"], "") and not re.fullmatch(out["a"]["pattern"], "가\n")
