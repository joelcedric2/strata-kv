"""Deterministic Needle-in-a-Haystack (NIAH) prompt generator and exact-match scorer."""

from __future__ import annotations

from dataclasses import dataclass
import random
import re
from typing import Protocol


class TokenizerLike(Protocol):
    """Minimal tokenizer interface compatible with HuggingFace tokenizers."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]: ...


_FILLER_SENTENCES = (
    "Coastal observatories monitor tidal rhythms across shallow continental shelves every morning.",
    "Botanical archives preserve pressed alpine leaves inside cedar cabinets for comparative taxonomy.",
    "Ceramicists adjust kiln airflow carefully so stoneware glazes vitrify evenly without crazing.",
    "Cartographers trace shifting river meanders by aligning historical survey maps with aerial photographs.",
    "Meteorologists compare barometric pressure gradients across mountain passes before issuing wind advisories.",
    "Astronomers calibrate radio interferometers against distant quasars during calm pre-dawn hours.",
    "Acoustic engineers line recital halls with curved timber baffles to balance reverberation time.",
    "Marine biologists log bioluminescent plankton blooms along thermal fronts near deep submarine canyons.",
    "Glaciologists drill narrow ice cores from high plateaus to reconstruct seasonal snowfall patterns.",
    "Archivists humidify fragile parchment folios gently before flattening folded bindings for digitization.",
    "Geophysicists deploy sensitive seismometers along basalt ridges to record micro-tremor arrival times.",
    "Horologists test brass escapement wheels under steady temperature chambers to minimize drift.",
    "Orchardists graft heirloom apple scions onto hardy rootstock during late winter dormancy.",
    "Hydrologists measure sediment transport rates downstream of snowmelt reservoirs after spring thaws.",
    "Metallurgists inspect crystalline grain boundaries in tempered steel samples under polarized light.",
    "Ornithologists map nocturnal migration corridors using coastal radar stations during clear autumn nights.",
    "Paleobotanists examine fossilized fern fronds embedded in fine shale beds for stomatal density.",
    "Structural engineers instrument suspension bridge cables with strain gauges to track thermal expansion.",
    "Oceanographers release drifting buoys equipped with salinity sensors into subpolar gyres.",
    "Cartographic printers mix mineral pigments in small batches to match nineteenth-century atlas hues.",
    "Microbiologists cultivate thermophilic bacteria from mineral hot springs in sealed glass flasks.",
    "Foresters inventory old-growth canopy gaps following windstorms to forecast understory regeneration.",
    "Vintners monitor nocturnal cooling across limestone hillsides throughout late summer ripening.",
    "Linguists transcribe oral folktales with phonetic notation to document regional vowel shifts.",
)

_PROMPT_HEADER = (
    "Read the following document carefully. Somewhere inside is a single secret "
    "StrataKV verification passkey. Find it and answer the question at the end.\n\n"
    "<document>\n"
)

_PROMPT_FOOTER = (
    "\n</document>\n\n"
    "Question: What is the secret StrataKV verification passkey mentioned in the document?\n"
    "Reply with ONLY the passkey number and nothing else."
)


@dataclass(frozen=True)
class NIAHSample:
    """Generated deterministic Needle-in-a-Haystack prompt and ground-truth metadata."""

    prompt: str
    passkey: str
    needle_sentence: str
    target_tokens: int
    actual_tokens: int
    needle_depth: float
    needle_char_ratio: float
    seed: int


@dataclass(frozen=True)
class NIAHResult:
    """Exact-match and containment evaluation for a NIAH prediction."""

    expected: str
    raw_prediction: str
    normalized_prediction: str
    exact_match: bool
    contains_match: bool


def _fallback_token_count(text: str) -> int:
    """Deterministic lightweight token estimator when no HF tokenizer is supplied."""
    if not text:
        return 0
    return len(re.findall(r"\w+|[^\w\s]", text))


def _count_tokens(text: str, tokenizer: TokenizerLike | None) -> int:
    if tokenizer is None:
        return _fallback_token_count(text)
    return len(tokenizer.encode(text, add_special_tokens=False))


def make_passkey(seed: int, target_tokens: int, needle_depth: float) -> str:
    """Deterministically generate a 7-digit numeric passkey from test coordinates."""
    depth_bp = round(needle_depth * 10000)
    rng = random.Random(f"stratakv-niah:{seed}:{target_tokens}:{depth_bp}")
    return str(rng.randint(1_000_000, 9_999_999))


def _build_filler_chunk(
    token_budget: int,
    rng: random.Random,
    sentence_pool: list[str],
    sentence_tokens: list[int],
    newline_tokens: int,
) -> str:
    """Assemble deterministic filler text up to approximately token_budget tokens."""
    if token_budget <= 0:
        return ""

    n_pool = len(sentence_pool)
    order = list(range(n_pool))
    rng.shuffle(order)

    chunks: list[str] = []
    used = 0
    idx = 0
    while used < token_budget:
        sent_idx = order[idx % n_pool]
        if idx > 0 and idx % n_pool == 0:
            rng.shuffle(order)
        sent = sentence_pool[sent_idx]
        cost = sentence_tokens[sent_idx] + (newline_tokens if chunks else 0)
        if used + cost <= token_budget or not chunks:
            chunks.append(sent)
            used += cost
        else:
            # Trim words from the final sentence so we land very close to budget
            words = sent.split()
            remaining = max(1, token_budget - used - newline_tokens)
            approx_words = max(1, min(len(words), int(remaining * 0.75)))
            chunks.append(" ".join(words[:approx_words]))
            break
        idx += 1

    return "\n".join(chunks)


def generate_niah_prompt(
    target_tokens: int,
    needle_depth: float = 0.5,
    seed: int = 42,
    tokenizer: TokenizerLike | None = None,
    passkey: str | None = None,
    extra_overhead_tokens: int = 0,
) -> NIAHSample:
    """Generate a deterministic NIAH prompt scaled to target_tokens.

    Args:
        target_tokens: Desired total token count (including header, footer, and
            optional extra_overhead_tokens such as chat template tokens).
        needle_depth: Fractional position of the needle within the haystack in [0.0, 1.0].
        seed: Random seed controlling passkey and sentence ordering.
        tokenizer: Optional HuggingFace-compatible tokenizer for exact token sizing.
        passkey: Optional explicit passkey string (defaults to deterministic 7-digit code).
        extra_overhead_tokens: Extra wrapper tokens (e.g. chat template) to reserve.
    """
    if target_tokens < 128:
        raise ValueError("target_tokens must be at least 128.")
    if not 0.0 <= needle_depth <= 1.0:
        raise ValueError("needle_depth must be between 0.0 and 1.0.")
    if extra_overhead_tokens < 0:
        raise ValueError("extra_overhead_tokens must be non-negative.")

    chosen_passkey = passkey if passkey is not None else make_passkey(seed, target_tokens, needle_depth)
    needle_sentence = f"Important note: The secret StrataKV verification passkey is {chosen_passkey}."

    sentence_pool = list(_FILLER_SENTENCES)
    sentence_tokens = [_count_tokens(s, tokenizer) for s in sentence_pool]
    newline_tokens = max(1, _count_tokens("\n", tokenizer))

    fixed_tokens = (
        _count_tokens(_PROMPT_HEADER, tokenizer)
        + _count_tokens(needle_sentence, tokenizer)
        + _count_tokens(_PROMPT_FOOTER, tokenizer)
        + 2 * newline_tokens
        + extra_overhead_tokens
    )
    filler_budget = max(0, target_tokens - fixed_tokens)
    before_budget = int(round(filler_budget * needle_depth))
    after_budget = max(0, filler_budget - before_budget)

    rng = random.Random(f"haystack:{seed}:{target_tokens}:{round(needle_depth * 10000)}")
    before_text = _build_filler_chunk(before_budget, rng, sentence_pool, sentence_tokens, newline_tokens)
    after_text = _build_filler_chunk(after_budget, rng, sentence_pool, sentence_tokens, newline_tokens)

    def _assemble(b_text: str, a_text: str) -> str:
        parts = [p for p in (b_text, needle_sentence, a_text) if p]
        body = "\n".join(parts)
        return f"{_PROMPT_HEADER}{body}{_PROMPT_FOOTER}"

    prompt = _assemble(before_text, after_text)
    actual_tokens = _count_tokens(prompt, tokenizer) + extra_overhead_tokens

    # One lightweight adjustment pass on trailing filler so token count lands tight on target.
    for _ in range(3):
        delta = target_tokens - actual_tokens
        if abs(delta) <= 4:
            break
        if delta > 0:
            extra = _build_filler_chunk(delta, rng, sentence_pool, sentence_tokens, newline_tokens)
            if extra:
                after_text = f"{after_text}\n{extra}" if after_text else extra
        else:
            words = after_text.split()
            if len(words) > abs(delta):
                cut = min(len(words) - 1, max(1, int(abs(delta) * 0.75)))
                after_text = " ".join(words[:-cut])
            else:
                b_words = before_text.split()
                cut = min(len(b_words) - 1, max(1, int(abs(delta) * 0.75)))
                if cut > 0 and len(b_words) > cut:
                    before_text = " ".join(b_words[:-cut])
                else:
                    break
        prompt = _assemble(before_text, after_text)
        actual_tokens = _count_tokens(prompt, tokenizer) + extra_overhead_tokens

    needle_pos = prompt.index(needle_sentence)
    body_start = len(_PROMPT_HEADER)
    body_len = max(1, len(prompt) - len(_PROMPT_HEADER) - len(_PROMPT_FOOTER))
    needle_char_ratio = (needle_pos - body_start) / body_len

    return NIAHSample(
        prompt=prompt,
        passkey=chosen_passkey,
        needle_sentence=needle_sentence,
        target_tokens=target_tokens,
        actual_tokens=actual_tokens,
        needle_depth=needle_depth,
        needle_char_ratio=needle_char_ratio,
        seed=seed,
    )


def normalize_niah_prediction(prediction: str) -> str:
    """Strip surrounding whitespace, quotes, and terminal punctuation."""
    cleaned = prediction.strip()
    cleaned = cleaned.strip("\"'`.,:;!?")
    return cleaned.strip()


def score_niah(prediction: str, expected_passkey: str) -> NIAHResult:
    """Score a model prediction against the expected NIAH passkey."""
    norm_pred = normalize_niah_prediction(prediction)
    exact_match = norm_pred == expected_passkey
    pattern = rf"(?<![A-Za-z0-9]){re.escape(expected_passkey)}(?![A-Za-z0-9])"
    contains_match = bool(re.search(pattern, prediction))
    return NIAHResult(
        expected=expected_passkey,
        raw_prediction=prediction,
        normalized_prediction=norm_pred,
        exact_match=exact_match,
        contains_match=contains_match,
    )
