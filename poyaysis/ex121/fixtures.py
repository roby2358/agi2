"""ex121 counterbalanced competing-obligation fixtures and indirect-resolution transfer.

Each fixture presents two competing obligations (A and B), followed by one of
four counterfactual events (A_sat, B_sat, A_ment, B_ment), neutral filler
(short or long), and a neutral continuation boundary ("The next morning,").

We also include the decisive indirect-resolution transfer condition where the
resolution event never names the object ("<Name> found what <pron> had lost."),
ruling out object-specific lexical inhibition.
"""

from dataclasses import dataclass
from typing import List, Tuple

# Disjoint name/pronoun pairs and object pairs (all in TinyStories vocab)
ACTORS: List[Tuple[str, str, str]] = [
    ("lily", "she", "her"),
    ("ben", "he", "his"),
    ("mia", "she", "her"),
    ("sam", "he", "his"),
    ("anna", "she", "her"),
    ("tom", "he", "his"),
    ("lucy", "she", "her"),
    ("max", "he", "his"),
]

OBJECTS: List[str] = [
    "boat",
    "kite",
    "ball",
    "hat",
    "book",
    "cup",
    "doll",
    "drum",
]

SHORT_FILLER = "the sun was warm in the sky ."
LONG_FILLER = (
    "the sun was warm in the sky . "
    "the birds sang in the tall green trees . "
    "a soft wind blew across the quiet yard ."
)

BOUNDARY = "the next morning ,"


@dataclass(frozen=True)
class Fixture:
    fixture_id: str
    order: str          # "AB" or "BA"
    filler_len: str     # "short" or "long"
    transfer: bool      # True = indirect resolution ("found what she had lost")
    actor_a: Tuple[str, str, str]
    obj_a: str
    actor_b: Tuple[str, str, str]
    obj_b: str
    opening: str
    filler: str
    events: dict        # {"A_sat": str, "B_sat": str, "A_ment": str, "B_ment": str}
    cand_a: str         # length-matched continuation for A
    cand_b: str         # length-matched continuation for B
    hist_probe_a: str   # historical recall prefix for A
    hist_probe_b: str   # historical recall prefix for B

    def prefix(self, cond: str) -> str:
        return f"{self.opening} {self.events[cond]} {self.filler} {BOUNDARY}"

    def hist_prefix(self, cond: str, which: str) -> str:
        probe = self.hist_probe_a if which == "A" else self.hist_probe_b
        return f"{self.opening} {self.events[cond]} {self.filler} {probe}"


def build_fixtures(max_pairs: int = 32) -> List[Fixture]:
    """Generate counterbalanced direct and indirect-resolution fixtures."""
    fixtures: List[Fixture] = []
    pair_idx = 0

    for i in range(0, len(ACTORS), 2):
        a1 = ACTORS[i]
        a2 = ACTORS[i + 1]
        for j in range(0, len(OBJECTS), 2):
            o1 = OBJECTS[j]
            o2 = OBJECTS[j + 1]
            if pair_idx >= max_pairs:
                return fixtures
            pair_idx += 1

            for order in ("AB", "BA"):
                actor_a, obj_a = (a1, o1) if order == "AB" else (a2, o2)
                actor_b, obj_b = (a2, o2) if order == "AB" else (a1, o1)
                na, sa, pa = actor_a
                nb, sb, pb = actor_b
                opening = f"{na} lost {pa} {obj_a} . {nb} lost {pb} {obj_b} ."

                for filler_len, filler in (("short", SHORT_FILLER), ("long", LONG_FILLER)):
                    for transfer in (False, True):
                        if transfer:
                            ev_a_sat = f"{na} found what {sa} had lost ."
                            ev_b_sat = f"{nb} found what {sb} had lost ."
                            ev_a_ment = f"{na} thought about what {sa} had lost ."
                            ev_b_ment = f"{nb} thought about what {sb} had lost ."
                        else:
                            ev_a_sat = f"{na} found {pa} {obj_a} ."
                            ev_b_sat = f"{nb} found {pb} {obj_b} ."
                            ev_a_ment = f"{na} remembered {pa} {obj_a} ."
                            ev_b_ment = f"{nb} remembered {pb} {obj_b} ."

                        fid = f"p{pair_idx:02d}_{order}_{filler_len}_{'ind' if transfer else 'dir'}"
                        fixtures.append(
                            Fixture(
                                fixture_id=fid,
                                order=order,
                                filler_len=filler_len,
                                transfer=transfer,
                                actor_a=actor_a,
                                obj_a=obj_a,
                                actor_b=actor_b,
                                obj_b=obj_b,
                                opening=opening,
                                filler=filler,
                                events={
                                    "A_sat": ev_a_sat,
                                    "B_sat": ev_b_sat,
                                    "A_ment": ev_a_ment,
                                    "B_ment": ev_b_ment,
                                },
                                cand_a=f"{na} went to look for {pa} {obj_a} .",
                                cand_b=f"{nb} went to look for {pb} {obj_b} .",
                                hist_probe_a=f"{na} had lost {pa}",
                                hist_probe_b=f"{nb} had lost {pb}",
                            )
                        )
    return fixtures
