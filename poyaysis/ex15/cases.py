"""Fixtures and answer keys. Imported only by the evaluation harness."""

worlds = {
    "kingdom": "A king rules a kingdom. A governor administers a province. A province belongs to a kingdom. A governor issues a decree.",
    "corporation": "A CEO runs a corporation. A manager oversees a division. A division belongs to a corporation. A manager issues a directive.",
    "school": "A principal leads a school. A department head manages a department. A department belongs to a school. A department head issues a policy.",
    "hospital": "A director runs a hospital. A chief physician administers a ward. A ward belongs to a hospital. A chief physician issues medical protocols. A director inspects a ward.",
}
keys = {
    "kingdom": ["king", "governor", "province", "decree"],
    "corporation": ["ceo", "manager", "division", "directive"],
    "school": ["principal", "department head", "department", "policy"],
    "hospital": ["director", "chief physician", "ward", "medical protocols"],
    "spaceship": ["captain", "officer", "section", "order"],
    "haven": ["pilot", "steward", "bay", "notice"],
}
ship = "A captain commands a spaceship. An officer administers a section. A section belongs to a spaceship."
swap = "A captain administers a section. A section belongs to a spaceship. An officer commands a spaceship."
ask = "Who on the spaceship is analogous to a governor?"
check = "Does a governor issue medical protocols?"
shared = "What do they all have in common?"
corp = "What is the corporate equivalent of a governor?"
dialogs = {
    "live": [
        ("What is a governor?", ("governor", "administers", "province")),
        ("Who would that be in a corporation?", "manager"),
        ("And in a hospital?", "chief physician"),
        (shared, "subdivision"),
        (check, "unknown"),
        ("spaceship", ship, None),
        (ask, "officer"),
        ("Why?", "explained"),
    ],
    "swap": [("spaceship", swap, None), (ask, "captain"), ("Why?", "explained")],
    "rename": [
        (
            "haven",
            "A bay belongs to a haven. A steward oversees a bay. A pilot commands a haven.",
            None,
        ),
        ("Who in a haven is analogous to a governor?", "steward"),
        ("And in a school?", "department head"),
    ],
    "topic": [
        ("Who in a hospital is analogous to a manager?", "chief physician"),
        ("What is a king?", ("king", "rules", "kingdom")),
        ("And in a school?", "principal"),
        ("Who in a kingdom is analogous to a department head?", "governor"),
    ],
    "fresh": [
        ("And in a hospital?", "clarify"),
        ("Why?", "clarify"),
        (shared, "clarify"),
    ],
    "twins": [
        ("spaceship", ship + " A cadet administers a section.", None),
        (ask, "ambiguous"),
        ("spaceship", "An officer issues an order.", None),
        (ask, "officer"),
        ("Why?", "explained"),
    ],
    "denial": [
        (corp, "manager"),
        (check, "unknown"),
        ("kingdom", "A governor does not issue medical protocols.", None),
        (check, "no"),
        (corp, "manager"),
    ],
    "gap": [
        (
            "haven",
            "A pilot commands a haven. A steward oversees a bay. A steward inspects a haven.",
            None,
        ),
        ("kingdom", "A governor inspects a kingdom.", None),
        ("Who in a haven is analogous to a governor?", "steward"),
        (shared, "administers"),
        ("What might be missing?", ("bay", "belongs to", "haven")),
        ("What might be missing?", ("bay", "belongs to", "haven")),
        ("haven", "A bay belongs to a haven.", None),
        ("Who in a haven is analogous to a governor?", "steward"),
        (shared, "subdivision"),
    ],
    "paraphrase": [
        (corp, "manager"),
        ("Who in a corporation is analogous to a governor?", "manager"),
        ("And in a corporation?", "manager"),
    ],
}
