#!/usr/bin/env python3
import tempfile
import unittest
from pathlib import Path

from play import query
from repl import Session


class Tests(unittest.TestCase):
    def setUp(self):
        self.s = Session()
        self.ask = self.s.respond

    def test_questions(self):
        self.ask(
            "yard | A dog barks. A dog barks at a cat. A dog belongs to a pack. A mason built a wall. A mason designed a tower. A lord chooses a chief."
        )
        for question in [
            "Does a dog bark?",
            "Does a dog bark at a cat?",
            "Does a dog belong to a pack?",
            "Did a mason build a wall?",
            "Did a mason design a tower?",
            "Does a lord choose a chief?",
        ]:
            self.assertIn("Yes, in yard", self.ask(question))
        self.assertIn("Unknown", self.ask("Does a dog bark at a mouse?"))
        self.assertIn("Unknown", self.ask("Does a mason design a tower?"))

    def test_usage_and_trace(self):
        for cmd in ["/export", "/facts", "/search", "/story"]:
            self.assertIn(cmd + " ", self.ask(cmd))
        self.ask("/read the king helps the pilot")
        self.assertIn("king helps pilot", self.ask("/why"))
        self.ask("/facts absent")
        self.assertNotIn("absent", self.s.mem.db)

    def test_source_question(self):
        self.ask("kingdom | A king appoints a governor.")
        q = "Who in expedition is like a king?"
        self.assertIn("Tied", self.ask(q))
        before = self.ask("/facts expedition")
        self.assertIn("king appoints governor", self.ask("/gaps"))
        self.assertIn("king appoints governor", self.ask("/ask"))
        self.ask("/answer unknown")
        self.assertIn("scientist", self.ask("/contenders"))
        self.assertIn("captain", self.ask("/answer captain"))
        self.assertIn("Could captain", self.ask("/gaps"))
        self.assertEqual(before, self.ask("/facts expedition"))
        self.assertIn("Tied", self.ask(q))
        self.ask("expedition | A captain appoints a deputy.")
        self.assertIn("Captain.", self.ask(q))

    def test_live_override(self):
        import numpy as np
        from unittest.mock import patch

        q = "Who in expedition is like a king?"
        pair = "kingdom", "expedition"
        self.assertIn("Tied", self.ask(q))
        base, left, right = self.s.mem.pair(*pair)
        with patch("numpy.linalg.svd", side_effect=AssertionError):
            self.ask("/install kingdom/king -> expedition/scientist")
            edited = self.s.mem.pair(*pair)[0]
            delta = (edited.ov().sum(0) - base.ov().sum(0)).round(10)
            self.assertEqual(np.linalg.matrix_rank(delta), 1)
            self.assertEqual(
                np.flatnonzero(delta.any(axis=0)).tolist(), [list(left).index("king")]
            )
        self.assertIn("Scientist.", self.ask(q))
        self.assertIn("Manual override", self.ask("/why"))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "edit.npz"
            self.s.mem.export(path)
            self.assertEqual(query(path, *pair, "king"), [(1.0, "scientist")])
        self.ask("/rollback kingdom -> expedition")
        self.assertIs(self.s.mem.pair(*pair)[0], base)
        self.assertIn("Tied", self.ask(q))
        self.ask("/undo")
        self.ask("expedition | An ace helps a chief.")
        self.assertIn("Scientist.", self.ask(q))
        self.ask("/undo")
        self.ask("/undo")
        self.assertIn("Tied", self.ask(q))
        with self.assertRaises(ValueError):
            self.ask("/install kingdom/king -> expedition/missing")

    def test_shared_grammar(self):
        self.assertIn("dog barks at cat", self.ask("/read a dog barks at a cat"))
        self.assertIn(
            "ishmael reports to starbuck", self.ask("/read Ishmael reports to Starbuck")
        )
        self.assertNotIn("sea", self.s.mem.db)
        self.ask(
            "sea | Ishmael reports to Starbuck. king helps pilot who warns queen. A dog barks."
        )
        self.assertEqual(self.ask("Who reports to Starbuck?"), "Ishmael.")
        self.assertIn("Yes, in sea", self.ask("Does Ishmael report to Starbuck?"))
        self.assertIn(
            "pilot —warns→ queen", self.ask("/walk sea | king | helps | warns")
        )
        self.ask("/undo")
        self.assertNotIn("sea", self.s.mem.db)
        self.ask("/teach sea | Ishmael knows Ahab. Ahab saw Pip.")
        self.assertIn("Yes, in sea", self.ask("Does Ishmael know Ahab?"))
        self.assertIn("Yes, in sea", self.ask("Did Ahab see Pip?"))
        self.ask("ship | Pip knows Starbuck.")
        self.assertIn("Pip.", self.ask("Who in ship is like Ishmael?"))
        for bad in [
            "A dog barks. king helps pilot who calls queen and guards princess",
            "A dog barks. king helps pilot who visits xyzzy",
            "Does a dog bark?",
        ]:
            with self.assertRaises(ValueError):
                self.ask("yard | " + bad)
            self.assertNotIn("yard", self.s.mem.db)

    def test_story_continuation(self):
        before = {world: list(rows) for world, rows in self.s.mem.db.items()}
        self.ask("Bob saw Lily. Lily cried.")
        first = self.ask("What might happen next?")
        self.assertIn("want, ask, be", first)
        self.assertIn("19 continuations", self.ask("/why"))
        self.assertEqual(first, self.ask("/next Anna saw Sam. Sam cried."))
        self.assertIn("be, hear, come", self.ask("/next Bob saw Lily. Bob cried."))
        self.assertIn("hear, come", self.ask("/next ? hear come"))
        self.assertEqual(before, self.s.mem.db)
        self.ask("/reset")
        self.assertIn("Try /next", self.ask("/next"))

    def test_story_grammar(self):
        self.ask("/read the king helps the pilot who is guarded by the queen")
        self.ask("/next")
        trace = self.ask("/why")
        self.assertIn("Sentence 1 · king help pilot", trace)
        self.assertIn("Sentence 1 · queen guard pilot", trace)
        self.ask("court | The king helps the pilot. The queen guards the pilot.")
        self.ask("/next")
        self.assertIn("Sentence 2 · queen guard pilot", self.ask("/why"))
        self.ask("/undo")
        self.assertIn("Try /next", self.ask("/next"))
        for line in [
            "/next Bob saw Lily. Lily never cried.",
            "/next king helps pilot who calls queen and guards princess",
            "/next Bob saw Lily. ? cry xyzzy",
        ]:
            with self.assertRaises(ValueError):
                self.ask(line)

    def test_sample(self):
        answers = [
            self.ask(line)
            for line in Path(__file__).with_name("example.txt").read_text().splitlines()
        ]
        for i, x in [
            (1, "Manager."),
            (2, "Chief physician."),
            (6, "Recorded"),
            (7, "Alpha."),
            (8, "Tied"),
            (13, "Captain."),
            (16, "Tied"),
            (19, "King."),
            (20, "Admiral."),
            (23, "Officer."),
            (26, "Admiral."),
            (27, "Story matches"),
        ]:
            self.assertIn(x, answers[i])

    def test_empty(self):
        self.ask("forest | A dog barks.")
        self.assertIn("No shared", self.ask("Who in forest is like a king?"))
        self.assertIn("No candidates", self.ask("/contenders"))

    def test_ambiguity(self):
        self.ask("island | A king rules an island.")
        self.assertIn("Specify", self.ask("Who in a school is like a king?"))
        self.assertIn("Principal", self.ask("Who in a school is like kingdom/king?"))

    def test_atomic(self):
        for phrase in ["A dog barks. nonsense.", "A dog never barks."]:
            with self.assertRaises(ValueError):
                self.ask("pack | " + phrase)
        self.assertNotIn("pack", self.s.mem.db)

    def test_reset(self):
        self.ask("/install")
        self.ask("/reset")
        self.assertIn("Admiral", self.ask("Who in fleet is like a king?"))
        self.assertIn("Nothing", self.ask("/undo"))

    def test_export(self):
        self.ask("Who in a hospital is like a king?")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "snapshot.npz"
            self.s.mem.export(path)
            with self.assertRaises(FileExistsError):
                self.s.mem.export(path)
            self.assertEqual(
                query(path, "kingdom", "hospital", "governor")[0],
                (1.0, "chief physician"),
            )
            self.ask("hospital | A doctor administers a ward.")
            self.assertFalse(self.s.mem.cache)
            self.assertNotIn(
                "doctor", str(query(path, "kingdom", "hospital", "governor"))
            )

    def test_appointment(self):
        self.ask(
            "ship | The chief navigator is appointed by the council. The chief navigator plans sea routes."
        )
        self.ask(
            "island | On the island, the elders choose the pathfinder. The pathfinder settles disputes."
        )
        self.assertIn(
            "Pathfinder", self.ask("Who on the island is like the chief navigator?")
        )
        why = self.ask("Why?")
        for word in ["council", "elders", "plans", "settles"]:
            self.assertIn(word, why)

    def test_gap_is_not_a_fact(self):
        self.ask("ship | A pilot administers a section. A section belongs to a ship.")
        self.ask("Who on a ship is like a governor?")
        self.assertIn("issues", self.ask("/gaps"))
        self.assertNotIn("issues", self.ask("/facts ship"))
        self.assertIn("Unknown", self.ask("Does a governor issue medical protocols?"))
        self.assertIn("Yes", self.ask("Does a governor issue a decree?"))

    def test_routes(self):
        self.ask("red | A rover guards a base.")
        self.ask("green | A guide helps a hiker.")
        q = "Who in green is like a rover?"
        self.assertIn("No shared", self.ask(q))
        self.ask("blue | A scout guards a post. A scout helps a pilot.")
        self.assertIn("indirect", self.ask(q))
        self.assertIn("0.2125", self.ask("/paths"))
        self.assertIn("scout guards post", self.ask("/why"))
        self.assertIn("No feature survives", self.ask("/why"))
        self.assertIn("indirect", self.ask("/gaps"))
        self.ask("yellow | A ranger guards a gate. A ranger helps a guest.")
        self.ask(q)
        paths = self.ask("/paths")
        self.assertIn("blue/scout", paths)
        self.assertIn("yellow/ranger", paths)
        self.assertEqual(paths.count("0.2125"), 2)
        self.ask("/undo")
        self.assertIn("No routes", self.ask("/paths"))
        self.ask("/undo")
        self.assertIn("No shared", self.ask(q))

    def test_story_search(self):
        self.assertIn("10,000 words", self.ask("/index"))
        self.assertIn("cat", self.ask("/search dog"))
        self.assertIn("tiger", self.ask("/search dog to tiger"))
        self.assertIn("↔", self.ask("/why"))
        self.assertIn("tiger", self.ask("/contenders"))
        self.assertNotIn("tiger", self.ask("/facts kingdom"))
        with self.assertRaises(ValueError):
            self.ask("/search xzydoesnotexist")
        self.assertIn("No routes", self.ask("/paths"))

    def test_walk(self):
        self.ask(
            "court | A king helps a pilot. A pilot helps a princess. A pilot helps a guard."
        )
        before = self.ask("/facts court")
        answer = self.ask("/walk court | king | helps | helps")
        self.assertIn("king —helps→ pilot —helps→ princess", answer)
        self.assertIn("pilot —helps→ guard", answer)
        self.assertEqual(answer, self.ask("/paths"))
        self.assertEqual(before, self.ask("/facts court"))
        self.assertNotIn("king helps princess", before)
        self.assertIn("No matching", self.ask("/walk court | princess | helps"))
        self.ask("/undo")
        with self.assertRaises(ValueError):
            self.ask("/walk court | king | helps")
        self.assertIn("town —in→ distance", self.ask("/walk @story | barber | in | in"))

    def test_suggestions(self):
        from routes import stories

        g = stories()
        dog = g.ids["dog"]
        before = dict(g.relations[dog])
        result = self.ask("/suggest dog on")
        self.assertIn("hypotheses", result)
        self.assertIn("Popularity", result)
        self.assertIn("dog on ground", result)
        self.assertIn("For ground", self.ask("/why"))
        rows = self.ask("/contenders").splitlines()
        self.assertEqual(len(rows), 10)
        for row in rows:
            b = g.ids[row.split()[3]]
            self.assertNotEqual(b, dog)
            self.assertNotIn(("on", b), before)
        self.assertEqual(before, g.relations[dog])
        self.assertIn("No routes", self.ask("/paths"))
        for bad in [
            "/suggest",
            "/suggest dog helps",
            "/suggest nonexistentword on",
            "/walk court",
            "/walk @story | dog | in | in | in",
        ]:
            with self.assertRaises(ValueError):
                self.ask(bad)

    def test_compiled_reading(self):
        self.assertIn("chief navigator", self.ask("/grammar chief n"))
        base = "the king helps the pilot "
        self.assertIn(
            "queen guards pilot",
            self.ask("/read " + base + "who is guarded by the queen"),
        )
        self.assertIn(
            "queen guards king",
            self.ask("/read " + base + "and is guarded by the queen"),
        )
        self.assertIn(
            "chief navigator helps pilot",
            self.ask("/read the pilot is helped by the chief navigator"),
        )
        self.assertNotIn("court", self.s.mem.db)
        self.assertIn("No recorded", self.ask("Who guards the pilot?"))

    def test_compiled_generation(self):
        text = self.ask("/say king | help | pilot | guard | princess")
        self.assertEqual(len(text.splitlines()), 2)
        for sentence in text.splitlines():
            rows = self.ask("/read " + sentence).splitlines()[1:]
            self.assertCountEqual(rows, ["king helps pilot", "pilot guards princess"])
        for args in ["king | help", "king | invent | princess", "xyzzy | help | pilot"]:
            with self.assertRaises(ValueError):
                self.ask("/say " + args)

    def test_compiled_teaching(self):
        self.ask("/teach court | the king helps the pilot who warns the princess")
        self.assertIn(
            "pilot —warns→ princess", self.ask("/walk court | king | helps | warns")
        )
        self.assertEqual(self.ask("Who warns the princess?"), "Pilot.")
        self.assertIn("Yes, in court", self.ask("Does the pilot warn the princess?"))
        for sentence in [
            "king helps pilot who warns queen and calls princess",
            "pilot is not helped by king",
            "king helps pilot?",
            "king helps pilot who visits xyzzy",
        ]:
            with self.assertRaises(ValueError):
                self.ask("/teach court | " + sentence)
        self.assertEqual(len(self.s.mem.db["court"]), 2)
        self.ask("/undo")
        self.assertNotIn("court", self.s.mem.db)

    def test_ccg(self):
        result = self.ask("/ccg Ishmael reports to Starbuck")
        for phrase in [
            "forward composition",
            "forward application",
            "backward application",
            "ishmael / report / starbuck",
        ]:
            self.assertIn(phrase, result)
        self.assertIn("forward composition", self.ask("/why"))
        self.assertIn("ishmael / know / ahab", self.ask("/ccg Ishmael knows Ahab"))
        for line in [
            "/ccg king reports pilot",
            "/ccg king helps pilot",
            "/ccg king knows to pilot",
        ]:
            with self.assertRaises(ValueError):
                self.ask(line)

    def test_probe(self):
        self.assertIn("Who receives", self.ask("/probe"))
        self.assertIn("Kept", self.ask("/answer unknown"))
        self.assertIn("Unrecognized", self.ask("/answer invalid"))
        self.assertIn("Which action", self.ask("/answer Ahab"))
        self.assertIn("left after right", self.ask("/answer report"))
        self.assertIn("Ahab", self.ask("/why"))
        with self.assertRaises(ValueError):
            self.ask("/teach court | /selected")
        self.ask("/probe")
        self.assertIn("right applies", self.ask("/answer starbuck"))
        self.ask("/reset")
        self.assertIn("No active", self.ask("/answer report"))

    def test_attachment(self):
        text = "/read king helps pilot who calls queen and guards princess"
        self.assertIn("Who guards princess?", self.ask(text))
        with self.assertRaises(ValueError):
            self.ask("/teach court | /selected")
        self.assertIn("pilot guards princess", self.ask("/answer pilot"))
        self.assertNotIn("court", self.s.mem.db)
        self.ask("/teach court | /selected")
        self.assertEqual(self.ask("Who guards princess?"), "Pilot.")
        self.ask("/undo")
        self.assertNotIn("court", self.s.mem.db)
        self.assertIn(
            "Whom does princess guard?",
            self.ask(text.replace("guards", "is guarded by")),
        )
        self.assertIn("princess guards king", self.ask("/answer king"))
        self.ask("/read king helps pilot")
        with self.assertRaises(ValueError):
            self.ask("/teach court | /selected")

    def test_role_question(self):
        self.ask("Who in an expedition is like a king?")
        self.assertIn("No recorded feature", self.ask("/ask"))
        self.ask("red | rover guards base.")
        self.ask(
            "blue | scout guards post. scout helps pilot. guide guards tower. guide calls captain."
        )
        question = "Who in blue is like a rover?"
        self.assertIn("Tied", self.ask(question))
        self.assertIn("calls", self.ask("/ask"))
        self.assertIn("scout", self.ask("/answer no"))
        self.assertNotIn("guide", self.ask("/contenders"))
        self.assertIn("guide calls captain", self.ask("/facts blue"))
        self.assertIn("Tied", self.ask(question))
        self.assertIn("No active", self.ask("/answer yes"))
