# ex15 — A conversational machine built from analogies

**Status — Completed. See [procedures and results](NOTES.md).** Can a machine learn about a new world during a conversation, work out how its parts correspond to a familiar world, and answer a question nobody supplied an answer to?

Start with controlled English. Give the machine a grammar and a way to fit and execute analogies. Withhold the particular correspondences we want it to discover. Allow new facts, new maps and newly compiled weights during the conversation. Use no gradient updates.

## 1. The conversation we want to have

This is a target transcript. The examples describe fictional organizations whose rules we supply. They make no claims about how real organizations work.

> **Human** What is a governor?\
> **Machine** A governor administers a province.\
> **Human** Who would that be in a corporation?\
> **Machine** A manager.\
> **Human** And in a hospital?\
> **Machine** A chief physician.\
> **Human** What do they all have in common?\
> **Machine** Each administers a subdivision of a larger organization.\
> **Human** Does a governor issue medical protocols?\
> **Machine** I know that a chief physician issues medical protocols. I have no evidence that a governor does.

Now introduce a world the machine has never seen.

> **Human** A captain commands a spaceship. An officer administers a section. A section belongs to a spaceship.\
> **Human** Who on the spaceship is analogous to a governor?\
> **Machine** An officer.\
> **Human** Why?\
> **Machine** An officer administers a section of a spaceship as a governor administers a province of a kingdom.

The last answer is the central test. Can the machine point to the relationships that made it choose an officer over a captain? If we change those relationships, will its answer change?

## 2. Give the machine facts

Begin with a kingdom and a corporation. Add a school and hospital once the two-world case works. Reserve the spaceship for live introduction. This table is a guide for constructing and scoring the worlds. Keep it outside the machine.

| Role to investigate | Kingdom | Corporation | School | Hospital |
|---|---|---|---|---|
| Leads the whole | King | CEO | Principal | Director |
| Administers a part | Governor | Manager | Department head | Chief physician |
| Part | Province | Division | Department | Ward |
| Instrument of authority | Decree | Directive | Policy | Protocol |

Describe each world independently. Include facts about who leads, who administers what, which parts belong to which whole, and who issues which instruments. Add a fact peculiar to one world. Keep the identity of the speaker, the turn and the original sentence with each assertion.

For the smallest trial, feed in these sentences.

| English | Intended semantic record |
|---|---|
| A king rules a kingdom. | `rules(king, kingdom)` |
| A governor administers a province. | `administers(governor, province)` |
| A province belongs to a kingdom. | `belongs_to(province, kingdom)` |
| A CEO runs a corporation. | `runs(CEO, corporation)` |
| A manager oversees a division. | `oversees(manager, division)` |
| A division belongs to a corporation. | `belongs_to(division, corporation)` |

Use a separate namespace for each world. Initially treat generic nouns as roles. We are asking about governors as a class. Tracking individual people who change jobs can wait.

## 3. Reuse the language machinery from ex04

Start with the [looped CCG parser](../ex04/README.md), [lexicon](../ex04/lexicon.ccg) and associative fact store. Combinatory Categorial Grammar gives us a way to combine words into larger expressions while composing their meanings. Ex04 already handles several kinds of questions, active and passive clauses, negation, modifiers, coordination and relative clauses. Run its existing tests first.

Extend the grammar only as the transcript requires. Check tokenization early. Ex04 expects single BPE tokens for lexical entries, so give multi-token terms such as “chief physician” a reversible name in the parser and preserve their surface forms for replies. A name entry may identify a noun phrase without identifying its counterpart in another world.

Add semantic operations for requesting an analogy, asking what several roles share and asking why. For example, “What is the corporate equivalent of a governor?” should yield something like `analogous_to(kingdom.governor, corporation, ?)`. The grammar supplies the operation and arguments. It must leave the answer slot empty.

Keep a small dialogue record containing the current topic, original source role, requested world, comparison set and evidence for the last answer. “And in a hospital?” changes the target while keeping the governor as source. “They” refers to the accumulated comparison set. “Why?” retrieves the last inference. Ask for clarification when two readings remain plausible. Test a topic change and a fresh session to catch stale references.

For replies, start with a small renderer for facts, comparisons, explanations and uncertainty. Preserve a record of the semantic answer before rendering it. Leave ex04's *Moby-Dick* Markov generator and embedding fallback disabled so a plausible completion cannot mask a failed inference.

## 4. Discover and execute the analogy

1. **Build the graphs.** Parse the assertions and inspect the resulting directed, labeled edges. Keep asserted, denied and inferred facts separate. First run the reasoning tests on hand-checked triples, then repeat from English to isolate parsing failures.
2. **Fit F.** Start with [ex08's alignment method](../ex08/NOTES.md) using explicit relation operators, known verb pairings and a declared set of anchors. Try the two whole organizations as one anchor pair. Withhold all tested role pairs. Compare against zero anchors and record any unresolved symmetries.
3. **Remove the verb dictionary in a separate trial.** Keep “rules” and “runs” distinct. On the tiny worlds enumerate candidate relation pairings, score how well each preserves the observed structure and retain ties. Record whether the evidence distinguishes the verbs as well as the roles. Do not silently supply a synonym through the lexicon.
4. **Compile the selected map.** Use [ex14's compiler](../ex14/NOTES.md) with hard routing first. For unequal world sizes, pad to a common dimension and exclude padding from retrieval. Compare the direct vector, compiled vector and decoded role. Repeat with soft routing and a distractor. Record which map and source the dialogue controller selected. The controller and graph solver are explicit parts of the system.
5. **Extract a shared description.** Follow the matched edges around the compared roles. Replace world-specific names with variables and retain the connected pattern supported across the worlds. For the governor example, look for `administers(person, part)` and `belongs_to(part, whole)` under the accepted relation correspondences. Give the renderer words for that pattern. Check that removing a supporting edge changes what the machine claims to know.
6. **Explain the answer.** Return the matched paths and their originating turns. Show which nearby candidate failed which constraint. If two candidates have identical support, report the ambiguity. A low residual alone cannot pick the intended analogy, as ex14's two ring maps showed.

For the spaceship trial, freeze the grammar, controller and evaluation rules before revealing its facts. Vocabulary may be known in advance. Its graph, fitted map and role pairings must be absent at startup. Log what is added or recompiled at each turn.

## 5. Find out where the analogy stops

Use [ex09's symmetry tests](../ex09/NOTES.md), [ex10's internal examples](../ex10/NOTES.md), [ex11's propagation results](../ex11/NOTES.md) and [ex12's exceptions](../ex12/NOTES.md) to design three variations.

- Give two officers identical duties. Ask which corresponds to the governor, then supply one distinguishing fact and ask again.
- Remove a fact that a shared pattern predicts. Ask whether the machine can propose it as a hypothesis and explain its source. Keep the proposal out of the asserted facts so it cannot become its own evidence.
- Ask about medical protocols once with no government evidence and once after explicitly denying the relation. The first warrants “unknown.” The second warrants “no.” Check whether the machine can retain the useful role analogy in both cases.

## 6. Decide what counts as success

Before running, set aside whole dialogues with unseen combinations of roles, worlds, question forms and follow-ups. Include renamed worlds, reordered assertions and a version in which the captain and officer exchange duties. Score against the facts in each version. Count repeated paraphrases separately from distinct reasoning problems.

Run the same questions with fact lookup alone, with the fitted map applied directly and with compiled attention. Give a separate oracle run the correct map to isolate execution failures. Shuffle the map or select the wrong address as negative controls. Clear dialogue state to test which questions genuinely depend on prior turns.

| Measurement | What to record |
|---|---|
| Language | Exact triples, question arguments and resolved references |
| Discovery | Held-out role and verb matches, competing candidates and commutation residual |
| Execution | Direct versus compiled vector error, top answer and routing mass |
| Conversation | Correct individual turns and complete dialogues, including the new world |
| Explanation | Whether every cited edge exists and supports the claimed correspondence |
| Boundaries | Unsupported assertions, appropriate uncertainty and recovery after clarification |

The minimum demonstration is a fresh conversation in which the machine learns a world from sentences, answers a held-out analogy, follows a reference across turns, justifies its answer and recognizes an unsupported extension. It must follow the changed duties in the counterfactual world. Report separately which successes required supplied verb pairings or anchors.

Save the lexicon changes, world descriptions, held-out dialogues, controls, fitted maps, compiler manifests and turn-by-turn traces. Record procedures, failures and observations in NOTES.md. [Ex13](../ex13/NOTES.md) leaves open what a larger trained system might discover. This experiment asks what we can assemble explicitly.

## 7. Follow-up questions — Can language itself be learned by analogy?

For ex15 we supply the grammar. Once we can follow a conversation through the system, turn the same questions back on language.

**Can we discover an intertwiner between linguistic structure and semantic structure?** Consider “The governor administers the province” and “The province is administered by the governor.” The grammatical subject changes. The administrator and the thing administered stay put. What operations on a parse correspond to operations on meaning? Which changes disappear entirely?

- Can we discover the active/passive correspondence from paired utterances and transfer it to a verb whose passive form we have never seen? Would “The province administers the governor” expose a system that merely recognizes the same nouns?
- Can several constructions yield a shared abstraction for who did what to whom? Where does it break under negation, quantification or a change in attachment?
- Can the relational position of an unfamiliar word tell us both its grammatical category and its likely semantic role? What evidence distinguishes two equally plausible readings?
- Can we run the CCG machinery in the other direction to generate several sentences from one meaning, then parse them back and check what survived?
- Could a follow-up such as “And in a hospital?” itself be understood by analogy with the previous question? Could the machine discover which parts to carry forward and which to replace?

Ultimately, how much of conversation consists of finding a familiar relational pattern, carrying it into a new setting, and noticing exactly where the correspondence ends?
