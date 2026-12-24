"""The batched runner must accept exactly the prose characters and lengths of the original decoder (no GPU, no vLLM)."""
import re
import string
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"scripts")]
from qwen_decoding import PROSE_ALPHABET  # noqa: E402
from synthesis_vllm import PROSE, with_alphabet  # noqa: E402


def test_alphabet_is_the_original_one_without_foreign_letters():
    one = re.compile(PROSE)
    assert {chr(i) for i in range(0x10000) if one.fullmatch(chr(i))} == set(PROSE_ALPHABET)-set('"\\_')-(set(string.ascii_letters)-set("AB"))


def test_length_limits_move_into_the_pattern_and_enums_stay():
    schema = dict(type="object", properties=dict(a=dict(type="string", minLength=1, maxLength=3), b=dict(type="string", enum=["F01"])))
    out = with_alphabet(schema)["properties"]
    assert out["b"] == dict(type="string", enum=["F01"])
    assert re.fullmatch(out["a"]["pattern"], "가나다") and not re.fullmatch(out["a"]["pattern"], "가나다라")
    assert not re.fullmatch(out["a"]["pattern"], "") and not re.fullmatch(out["a"]["pattern"], "가\n")
