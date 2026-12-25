"""JSON-constrained decoding with lm-format-enforcer 0.11.3, restricted to Korean prose."""

import transformers
import transformers.tokenization_utils as tokenization_utils

if not hasattr(tokenization_utils, "PreTrainedTokenizerBase"):  # moved in transformers 5
    tokenization_utils.PreTrainedTokenizerBase = transformers.PreTrainedTokenizerBase

from lmformatenforcer import CharacterLevelParserConfig, JsonSchemaParser  # noqa: E402
from lmformatenforcer.integrations.transformers import (  # noqa: E402
    build_token_enforcer_tokenizer_data,
    build_transformers_prefix_allowed_tokens_fn,
)

PROSE_ALPHABET = (
    "".join(chr(i) for i in range(32, 127))
    + "".join(chr(i) for i in range(0xAC00, 0xD7A4))
    + "".join(chr(i) for i in range(0x3131, 0x318F))
    + "·‘’“”…—"
)
BOUNDARY_PUNCTUATION = ".,!?;:…—·)]} \t"


def build_tokenizer_data(tokenizer, prose_filter="korean", forbid_numeric_prose=True):
    data = build_token_enforcer_tokenizer_data(tokenizer)
    data.prose_filter = prose_filter
    data.forbid_numeric_prose = forbid_numeric_prose
    data.closing_boundary_tokens = []
    for token_id, text, _ in data.regular_tokens:
        before = text.split('"', 1)[0]
        if (
            '"' in text
            and before
            and len(before) <= 4
            and all(c in BOUNDARY_PUNCTUATION for c in before)
            and not text.endswith('"')
        ):
            data.closing_boundary_tokens.append((token_id, text))
    if prose_filter == "none" and not forbid_numeric_prose:
        return data
    # The free-text cache bypasses the parser alphabet, so it is rebuilt with the same characters.
    # Partial UTF-8 tokens are left out because combining them would bypass the filter.
    original = data.tokenizer_tree.json_freetext_tokens
    filtered = type(original)(data.use_bitmask, data.vocab_size)
    if prose_filter == "korean":
        allowed = set(PROSE_ALPHABET)
    else:
        allowed = set("".join(text for _, text, _ in data.regular_tokens)) - set("�")
    allowed -= set("0123456789\\") if forbid_numeric_prose else set("\\")
    for token_id, text, _ in data.regular_tokens:
        if all(character in allowed for character in text):
            filtered.add_token(text, token_id)
    filtered.freeze()
    data.tokenizer_tree.json_freetext_tokens = filtered
    return data


def build_schema_decoder(tokenizer_data, schema, prose_filter="korean", field_order=False):
    """``prefix_allowed_tokens_fn`` for ``generate``; ``field_order`` forces the schema order of the fields."""
    config = CharacterLevelParserConfig(force_json_field_order=field_order)
    config.alphabet = (
        PROSE_ALPHABET
        if prose_filter == "korean"
        else "".join(chr(i) for i in range(0x110000) if not 0xD800 <= i <= 0xDFFF)
    )
    base = build_transformers_prefix_allowed_tokens_fn(tokenizer_data, JsonSchemaParser(schema, config=config))
    base.token_enforcer.root_parser.config = config  # TokenEnforcer overwrites it with the tokenizer alphabet
    return ClosingBoundaryTokens(base, tokenizer_data)


class ClosingBoundaryTokens:
    """Also allow tokens such as ``.",`` that close a JSON string mid-token, which the library's cache misses."""

    def __init__(self, base, data):
        self.base, self.token_enforcer, self.data = base, base.token_enforcer, data

    def __call__(self, batch_id, sent):
        allowed = self.base(batch_id, sent)
        state = self.token_enforcer.prefix_states.get(tuple(sent.tolist()))
        if state is None or not self.in_free_text(state.parser):
            return allowed
        additional = [token for token, text in self.data.closing_boundary_tokens if self.accepts(state.parser, text)]
        return allowed + additional if additional else allowed

    @staticmethod
    def in_free_text(parser):
        key = parser.shortcut_key()
        return isinstance(key, tuple) and key[0] == "json_freetext"

    def accepts(self, parser, text):
        try:
            for char in text:
                if self.in_free_text(parser) and char != '"':
                    if self.data.prose_filter == "korean" and char not in PROSE_ALPHABET:
                        return False
                    if self.data.forbid_numeric_prose and (char.isdecimal() or char == "\\"):
                        return False
                if char not in parser.get_allowed_characters():
                    return False
                parser = parser.add_character(char)
        except (ValueError, KeyError, IndexError):
            return False
        return True
