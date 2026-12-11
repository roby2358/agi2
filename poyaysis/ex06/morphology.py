"""Rule-based English verb morphology for open-vocabulary two-way HPSG.

Maps arbitrary English verbs between:
  - base form   : "chase", "fly", "watch", "eat", "report to"
  - 3sg finite  : "chases", "flies", "watches", "eats", "reports to"
  - past part.  : "chased", "flown", "watched", "eaten", "reported to"
"""

from __future__ import annotations

from dataclasses import dataclass

VOWELS = frozenset("aeiou")

# Compact table of common irregular verbs: base -> (3sg, past_participle)
IRREGULAR_VERBS: dict[str, tuple[str, str]] = {
    "be": ("is", "been"),
    "have": ("has", "had"),
    "do": ("does", "done"),
    "go": ("goes", "gone"),
    "say": ("says", "said"),
    "make": ("makes", "made"),
    "know": ("knows", "known"),
    "think": ("thinks", "thought"),
    "take": ("takes", "taken"),
    "see": ("sees", "seen"),
    "come": ("comes", "come"),
    "give": ("gives", "given"),
    "find": ("finds", "found"),
    "tell": ("tells", "told"),
    "become": ("becomes", "become"),
    "show": ("shows", "shown"),
    "leave": ("leaves", "left"),
    "feel": ("feels", "felt"),
    "put": ("puts", "put"),
    "bring": ("brings", "brought"),
    "begin": ("begins", "begun"),
    "keep": ("keeps", "kept"),
    "hold": ("holds", "held"),
    "write": ("writes", "written"),
    "stand": ("stands", "stood"),
    "hear": ("hears", "heard"),
    "let": ("lets", "let"),
    "mean": ("means", "meant"),
    "set": ("sets", "set"),
    "meet": ("meets", "met"),
    "run": ("runs", "run"),
    "pay": ("pays", "paid"),
    "sit": ("sits", "sat"),
    "speak": ("speaks", "spoken"),
    "lead": ("leads", "led"),
    "read": ("reads", "read"),
    "grow": ("grows", "grown"),
    "lose": ("loses", "lost"),
    "fall": ("falls", "fallen"),
    "send": ("sends", "sent"),
    "build": ("builds", "built"),
    "understand": ("understands", "understood"),
    "draw": ("draws", "drawn"),
    "break": ("breaks", "broken"),
    "spend": ("spends", "spent"),
    "cut": ("cuts", "cut"),
    "rise": ("rises", "risen"),
    "drive": ("drives", "driven"),
    "buy": ("buys", "bought"),
    "wear": ("wears", "worn"),
    "choose": ("chooses", "chosen"),
    "eat": ("eats", "eaten"),
    "teach": ("teaches", "taught"),
    "catch": ("catches", "caught"),
    "sell": ("sells", "sold"),
    "bite": ("bites", "bitten"),
    "hide": ("hides", "hidden"),
    "ride": ("rides", "ridden"),
    "throw": ("throws", "thrown"),
    "blow": ("blows", "blown"),
    "fly": ("flies", "flown"),
    "tear": ("tears", "torn"),
    "steal": ("steals", "stolen"),
    "wake": ("wakes", "woken"),
    "forget": ("forgets", "forgotten"),
    "forgive": ("forgives", "forgiven"),
    "freeze": ("freezes", "frozen"),
    "drink": ("drinks", "drunk"),
    "sing": ("sings", "sung"),
    "swim": ("swims", "swum"),
    "win": ("wins", "won"),
    "shoot": ("shoots", "shot"),
    "feed": ("feeds", "fed"),
    "hit": ("hits", "hit"),
    "strike": ("strikes", "struck"),
    "seek": ("seeks", "sought"),
    "fight": ("fights", "fought"),
    "beat": ("beats", "beaten"),
    "shake": ("shakes", "shaken"),
    "sink": ("sinks", "sunk"),
    "wear": ("wears", "worn"),
}

# Reverse lookup from inflected irregular forms -> base lemma
_IRREGULAR_REV: dict[str, str] = {}
for _base, (_fin, _part) in IRREGULAR_VERBS.items():
    _IRREGULAR_REV[_base] = _base
    _IRREGULAR_REV[_fin] = _base
    _IRREGULAR_REV[_part] = _base


@dataclass(frozen=True)
class VerbForms:
    base: str
    fin: str
    part: str


VERB_PARTICLES = frozenset({
    "to", "at", "in", "on", "for", "with", "from", "about", "of", "into", "over", "under", "after",
})


def _split_particle(verb_str: str) -> tuple[str, str]:
    """Split optional trailing prepositional particle like 'look at' -> ('look', ' at')."""
    parts = verb_str.strip().lower().split()
    if len(parts) >= 2 and parts[-1] in VERB_PARTICLES:
        return parts[0], " " + parts[-1]
    return verb_str.strip().lower(), ""


def lemmatize_verb(surface: str) -> str:
    """Normalize an inflected English verb (3sg, past participle, or base) to its base lemma."""
    word, particle = _split_particle(surface)
    if not word:
        return surface

    if word in _IRREGULAR_REV:
        return _IRREGULAR_REV[word] + particle

    # Past participle / past tense regular forms
    if word.endswith("ied") and len(word) > 4:
        return word[:-3] + "y" + particle
    if word.endswith("ed") and len(word) > 3:
        stem = word[:-2]
        # Doubled final consonant: stopped -> stop, hugged -> hug
        if (
            len(stem) >= 3
            and stem[-1] == stem[-2]
            and stem[-1] not in VOWELS
            and stem[-1] not in "lsz"
        ):
            return stem[:-1] + particle
        # Silent-e restoration: chased -> chase, loved -> love, hated -> hate
        if _needs_silent_e(stem):
            return stem + "e" + particle
        return stem + particle

    # 3rd-person singular present regular forms
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y" + particle
    if word.endswith(("ches", "shes", "sses", "xes", "zes")) and len(word) > 4:
        return word[:-2] + particle
    if word.endswith("s") and not word.endswith(("ss", "us", "is")) and len(word) > 2:
        return word[:-1] + particle

    return word + particle


def _needs_silent_e(stem: str) -> bool:
    """Heuristic for restoring silent final 'e' stripped before '-ed'."""
    if len(stem) < 2:
        return False
    # Common endings where -ed came from -e + d:
    # -as (chas->chase), -ov (lov->love), -at (hat->hate), -ik (lik->like),
    # -ak (bak->bake), -am (nam->name), -av (sav->save), -ic (slic->slice),
    # -id (hid->hide), -ir (admire->admir), -is (prais->praise), -iv (liv->live),
    # -iz (realiz->realize), -od (cod->code), -ok (jok->joke), -op (hop->hope),
    # -or (ador->adore), -os (clos->close), -ot (vot->vote), -us (us->use),
    # -ut (mut->mute), -ud (includ->include), -ur (cur->cure), -ag (cag->cage),
    # -ng (chang->change), -dg (judg->judge), -nc (danc->dance), -rc (forc->force),
    # -rv (serv->serve), -lv (solv->solve), -tl (battl->battle), -bl (tumbl->tumble)
    if stem.endswith(("dg", "nc", "rc", "rv", "lv", "bl", "tl", "pl", "gl", "kl", "zl", "dl", "fl", "cg")):
        return True
    if stem.endswith(("ng",)) and len(stem) >= 4 and stem[-3] == "a":
        return True
    # Single vowel + single consonant (not w/x/y) in short stems like chas, lov, lik, hat, us, admir, prais
    if len(stem) >= 2 and stem[-1] not in VOWELS and stem[-1] not in "wxyr":
        if stem[-2] in VOWELS:
            # Exclude double-vowel + consonant except 'ai' (praise) / 'ea' (please) / 'ou' (rouse)
            if len(stem) >= 3 and stem[-3] in VOWELS:
                return stem.endswith(("ais", "eas", "ous", "iev"))
            # Exclude common non-silent-e stems ending in -en, -er, -el, -et, -it, -in, -an, -on
            if stem.endswith(("en", "el", "et", "in", "on", "an", "al", "ul", "om")):
                return False
            # Common silent-e C-endings: v, z, c, s, k, m, p, t, d, g
            if stem[-1] in "vzcs":
                return True
            if stem.endswith(("ik", "ak", "ok", "uk", "am", "im", "om", "at", "ot", "ut", "id", "od", "ud", "ag", "ig", "og", "ug")):
                return True
    if stem.endswith(("ir", "or", "ur", "ar")) and len(stem) >= 3 and stem[-3] not in VOWELS:
        if stem.endswith(("mir", "dor", "cur", "car", "dar", "shar", "spar", "star", "stor", "scor", "plor", "gnor")):
            return True
    return False


def inflect_verb(base_or_surface: str) -> VerbForms:
    """Return (base, 3sg_finite, past_participle) for any English verb."""
    base_full = lemmatize_verb(base_or_surface)
    word, particle = _split_particle(base_full)

    if word in IRREGULAR_VERBS:
        fin, part = IRREGULAR_VERBS[word]
        return VerbForms(base=word + particle, fin=fin + particle, part=part + particle)

    # 3rd-person singular present
    if word.endswith("y") and len(word) >= 2 and word[-2] not in VOWELS:
        fin = word[:-1] + "ies"
    elif word.endswith(("ch", "sh", "s", "x", "z", "o")):
        fin = word + "es"
    else:
        fin = word + "s"

    # Past participle
    if word.endswith("e"):
        part = word + "d"
    elif word.endswith("y") and len(word) >= 2 and word[-2] not in VOWELS:
        part = word[:-1] + "ied"
    elif (
        len(word) >= 3
        and len(word) <= 4
        and word[-1] not in VOWELS
        and word[-1] not in "wxy"
        and word[-2] in VOWELS
        and word[-3] not in VOWELS
    ):
        # Short CVC verbs double final consonant: stop -> stopped, hug -> hugged
        part = word + word[-1] + "ed"
    else:
        part = word + "ed"

    return VerbForms(base=word + particle, fin=fin + particle, part=part + particle)
