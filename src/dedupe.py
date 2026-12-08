"""Stage 1 of duplicate detection: cheap, deterministic code, no LLM.

For each email we look back at EARLIER emails only (the first copy is the
original; later copies are the duplicates) and report:
  - exact_of:   an earlier email whose normalised text AND subject are identical -> a certain duplicate
  - candidates: earlier emails that are similar enough (>= T_LOW) to need a closer
                look by the Stage 2 LLM verifier

Two similarity measures:
  - jaccard over word 3-gram "shingles": fast, used only as a prefilter to skip
    obviously different pairs
  - similarity (difflib word-level ratio): slower but order-aware, used for the real score
"""
import difflib

from src.normalise import subject_key, tokens

T_LOW = 0.6       # similarity at or above this -> send pair to Stage 2 (chosen by hand inspection)
PREFILTER = 0.2   # jaccard below this -> skip the expensive comparison
TOP_K = 3         # keep at most this many candidates per email


def shingles(words: list[str], n: int = 3) -> set[tuple[str, ...]]:
    """All runs of n consecutive words, e.g. ['a','b','c','d'] -> {(a,b,c), (b,c,d)}.

    Texts shorter than n words become a single shingle so they are not empty.
    """
    if len(words) < n:
        return {tuple(words)} if words else set()
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def jaccard(a: set, b: set) -> float:
    """Shared items / all items. 0.0 when both sets are empty (avoid dividing by zero)."""
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def similarity(words_a: list[str], words_b: list[str]) -> float:
    """How much of the two word sequences line up, from 0.0 to 1.0.

    autojunk=False: difflib otherwise ignores very common words in long texts,
    which would distort scores for long contract emails.
    """
    return difflib.SequenceMatcher(None, words_a, words_b, autojunk=False).ratio()


def find_candidates(emails: list[dict], t_low: float = T_LOW,
                    prefilter: float = PREFILTER, top_k: int = TOP_K) -> dict[str, dict]:
    """For every email: {"exact_of": id or None, "candidates": [(earlier_id, score), ...]}."""
    # Compute tokens and shingles once per email, not once per pair.
    toks = [tokens(e) for e in emails]
    shings = [shingles(t) for t in toks]
    subjects = [subject_key(e) for e in emails]

    results = {}
    for i, email in enumerate(emails):
        exact_of = None
        scored = []
        for j in range(i):                         # earlier emails only
            # Exact = same body+attachments AND same subject (ignoring Re:/Fwd:).
            # Same body but different subject is NOT certain -> falls through to scoring.
            if toks[i] and toks[i] == toks[j] and subjects[i] == subjects[j]:
                exact_of = emails[j]["id"]         # earliest match, since j counts up
                break
            if jaccard(shings[i], shings[j]) < prefilter:
                continue                           # cheap skip
            score = similarity(toks[i], toks[j])
            if score >= t_low:
                scored.append((emails[j]["id"], round(score, 3)))

        if exact_of:
            candidates = []                        # certain duplicate: nothing to verify
        else:
            candidates = sorted(scored, key=lambda pair: pair[1], reverse=True)[:top_k]
        results[email["id"]] = {"exact_of": exact_of, "candidates": candidates}
    return results
