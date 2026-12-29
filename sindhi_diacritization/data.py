"""Synthetic Sindhi Arabic-script lexicon and grammar.

IMPORTANT HONESTY NOTE
----------------------
This is a *generative synthetic grammar*, not real Sindhi corpus data.
No real Sindhi text was used anywhere in this project.  The character
inventory borrows letters from the Sindhi Arabic script (including
Sindhi-specific letters such as ڀ ڄ ڇ ڍ ڙ ڪ ڳ ڱ ڻ), but roots, templates
and diacritic assignment rules are invented so that generalisation can be
measured under controlled, root-disjoint and template-disjoint splits.

Grammar summary
---------------
A word is::

    [melody prefix] [root consonant x3] [stress suffix] [final carrier]

with an optional long-vowel carrier ``ا`` inserted after the first root
consonant (probability ``CARRIER_PROB``).

* The melody prefix character encodes one of three vowel melodies.
* The stress suffix character encodes which root slot (0, 1 or 2) carries
  stress; the stressed root consonant is labelled SHADDA (gemination
  marker).  This is a deliberate simplification of the synthetic scheme:
  the stressed slot's label does not also encode its vowel quality, so
  melody and stress are *separately* recoverable pieces of evidence and
  held-out (melody, stress) combinations are compositionally learnable
  by a linear model.
* A *template* is the pair ``(melody, stress)`` -- 9 combinations.
  Training sees only 6 of them; 3 diagonal combinations are held out so
  the model must compose melody and stress evidence it has only ever
  seen separately (compositional generalisation).
* Base vowel of root slot ``s`` under melody ``m`` is
  ``MELODY_PATTERNS[m][s]``, then three synthetic phonological rules
  apply, in order:

  1. Lowering: a KASRA next to a guttural/emphatic consonant -> FATHA.
  2. Labial rounding: a KASRA on a labial in slot 1 -> DAMMA.
  3. Nasal harmony: a FATHA before a nasal consonant -> DAMMA.
  4. Coda devoicing: an unstressed guttural/emphatic in slot 2 -> SUKUN.

Labels (one per character): NONE, FATHA, DAMMA, KASRA, SUKUN, SHADDA.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

LABELS: tuple[str, ...] = (
    "NONE",
    "FATHA",
    "DAMMA",
    "KASRA",
    "SUKUN",
    "SHADDA",
)
LABEL_TO_INDEX = {label: i for i, label in enumerate(LABELS)}

# Consonant inventory: character -> synthetic phonological class.
# Includes Sindhi-specific letters (ڀ ڄ ڇ ڍ ڙ ڦ ڪ ڳ ڱ ڻ).
CONSONANT_CLASS: dict[str, str] = {
    # labial
    "ب": "labial", "ڀ": "labial", "پ": "labial", "ف": "labial", "ڦ": "labial",
    # dental / alveolar
    "ت": "dental", "ٿ": "dental", "د": "dental", "ڌ": "dental", "ڍ": "dental",
    "ذ": "dental", "س": "dental", "ز": "dental", "ل": "dental", "ر": "dental",
    # emphatic
    "ص": "emphatic", "ض": "emphatic", "ط": "emphatic", "ظ": "emphatic", "ڙ": "emphatic",
    # guttural
    "ح": "guttural", "خ": "guttural", "ع": "guttural", "غ": "guttural", "ه": "guttural",
    # velar
    "ڪ": "velar", "گ": "velar", "ق": "velar", "ڳ": "velar",
    # palatal
    "ج": "palatal", "ڄ": "palatal", "چ": "palatal", "ڇ": "palatal", "ش": "palatal",
    # nasal
    "م": "nasal", "ن": "nasal", "ڻ": "nasal", "ڱ": "nasal",
}
CONSONANTS: tuple[str, ...] = tuple(CONSONANT_CLASS)

MELODY_PREFIXES: tuple[str, str, str] = ("ا", "و", "ي")
STRESS_SUFFIXES: tuple[str, str, str] = ("ن", "م", "ل")
FINAL_CARRIERS: tuple[str, str] = ("ه", "ا")
CARRIER = "ا"
CARRIER_PROB = 0.25

MELODY_PATTERNS: tuple[tuple[str, str, str], ...] = (
    ("FATHA", "KASRA", "FATHA"),
    ("DAMMA", "FATHA", "KASRA"),
    ("KASRA", "DAMMA", "DAMMA"),
)

ALL_TEMPLATES: tuple[tuple[int, int], ...] = tuple(
    (m, s) for m in range(3) for s in range(3)
)
# Diagonal combinations are never seen in training.
HELD_OUT_TEMPLATES: tuple[tuple[int, int], ...] = ((0, 0), (1, 1), (2, 2))
TRAIN_TEMPLATES: tuple[tuple[int, int], ...] = tuple(
    t for t in ALL_TEMPLATES if t not in HELD_OUT_TEMPLATES
)

def char_class(char: str) -> str:
    """Phonological class of a character ('carrier' for non-consonants)."""
    return CONSONANT_CLASS.get(char, "carrier")


def root_vowel(root: tuple[str, str, str], slot: int, melody: int, stress: int) -> str:
    """Diacritic label for one root consonant under the synthetic rules."""
    if not 0 <= slot <= 2:
        raise ValueError(f"slot must be 0..2, got {slot}")
    vowel = MELODY_PATTERNS[melody][slot]
    cls = CONSONANT_CLASS[root[slot]]
    # 1. Lowering next to guttural / emphatic consonants.
    if vowel == "KASRA" and cls in ("guttural", "emphatic"):
        vowel = "FATHA"
    # 2. Labial rounding in the middle slot.
    if vowel == "KASRA" and cls == "labial" and slot == 1:
        vowel = "DAMMA"
    # 3. Nasal harmony: FATHA before a nasal becomes DAMMA.
    if vowel == "FATHA" and slot < 2 and CONSONANT_CLASS[root[slot + 1]] == "nasal":
        vowel = "DAMMA"
    # 4. Coda devoicing of an unstressed guttural / emphatic.
    if slot == 2 and stress != 2 and cls in ("guttural", "emphatic"):
        return "SUKUN"
    if slot == stress:
        return "SHADDA"
    return vowel


@dataclass(frozen=True)
class Example:
    """One synthetic word with a diacritic label per character."""

    chars: tuple[str, ...]
    labels: tuple[str, ...]
    root: tuple[str, str, str]
    template: tuple[int, int]  # (melody, stress)

    @property
    def word(self) -> str:
        return "".join(self.chars)

    def __len__(self) -> int:
        return len(self.chars)


def make_example(
    root: tuple[str, str, str],
    template: tuple[int, int],
    rng: random.Random,
) -> Example:
    """Realise one word from a root + template under the grammar."""
    melody, stress = template
    chars: list[str] = [MELODY_PREFIXES[melody]]
    labels: list[str] = ["NONE"]
    for slot in range(3):
        chars.append(root[slot])
        labels.append(root_vowel(root, slot, melody, stress))
        if slot == 0 and rng.random() < CARRIER_PROB:
            chars.append(CARRIER)
            labels.append("NONE")
    chars.append(STRESS_SUFFIXES[stress])
    labels.append("SUKUN")
    chars.append(rng.choice(FINAL_CARRIERS))
    labels.append("NONE")
    return Example(tuple(chars), tuple(labels), tuple(root), tuple(template))


def sample_roots(n: int, rng: random.Random) -> list[tuple[str, str, str]]:
    """Sample ``n`` distinct roots, each 3 distinct consonants."""
    roots: set[tuple[str, str, str]] = set()
    while len(roots) < n:
        roots.add(tuple(rng.sample(CONSONANTS, 3)))  # type: ignore[arg-type]
    return sorted(roots)


@dataclass
class Dataset:
    """Train set plus four evaluation splits."""

    train: list[Example]
    seen: list[Example]               # train roots x train templates
    unseen_root: list[Example]        # new roots x train templates
    unseen_template: list[Example]    # train roots x held-out templates
    unseen_combination: list[Example] # new roots x held-out templates
    train_roots: list[tuple[str, str, str]]
    test_roots: list[tuple[str, str, str]]

    def splits(self) -> dict[str, list[Example]]:
        return {
            "seen": self.seen,
            "unseen_root": self.unseen_root,
            "unseen_template": self.unseen_template,
            "unseen_combination": self.unseen_combination,
        }


def _generate(
    roots: list[tuple[str, str, str]],
    templates: tuple[tuple[int, int], ...],
    n: int,
    rng: random.Random,
) -> list[Example]:
    return [
        make_example(rng.choice(roots), rng.choice(templates), rng)
        for _ in range(n)
    ]


def build_dataset(
    seed: int = 42,
    n_train: int = 6000,
    n_test_per_split: int = 1200,
    n_train_roots: int = 400,
    n_test_roots: int = 400,
) -> Dataset:
    """Build the full synthetic dataset with disjoint root/template splits.

    Root disjointness: test roots are sampled from the complement of the
    training root set, so no root in ``unseen_root`` /
    ``unseen_combination`` ever occurs in training.  Template
    disjointness: ``HELD_OUT_TEMPLATES`` never occur in training.
    """
    rng = random.Random(seed)
    all_roots = sample_roots(n_train_roots + n_test_roots, rng)
    train_roots, test_roots = all_roots[:n_train_roots], all_roots[n_train_roots:]
    return Dataset(
        train=_generate(train_roots, TRAIN_TEMPLATES, n_train, rng),
        seen=_generate(train_roots, TRAIN_TEMPLATES, n_test_per_split, rng),
        unseen_root=_generate(test_roots, TRAIN_TEMPLATES, n_test_per_split, rng),
        unseen_template=_generate(
            train_roots, HELD_OUT_TEMPLATES, n_test_per_split, rng
        ),
        unseen_combination=_generate(
            test_roots, HELD_OUT_TEMPLATES, n_test_per_split, rng
        ),
        train_roots=train_roots,
        test_roots=test_roots,
    )
