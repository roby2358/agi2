# Ex47 · Bring the grounded grammar into SOTA

Run `./poyaysis/sota/run.sh` from the repository root and follow [the grammar example](../sota/README.md#read-and-generate-with-the-compiled-grammar). Run `.venv/bin/python -m unittest discover -s poyaysis/sota` for the regression suite. All 15 tests passed.

Load the ex45 model and ex46 attachment bindings directly. No CCG parser, source stories, training process or demonstration graphs are needed to read or generate these constructions at runtime. Keep ex44's unrestricted suffix guesses out of memory. Explicit teaching requires a unique grounded reading and uses the same fact limit, cache invalidation and undo history as existing teaching. The grammar handles regular third-person forms. The bridge adds s to each recovered predicate stem to match session storage.

The two queen examples assign guards to different objects. Generation traverses the supplied path forward in the active voice and backward in the passive voice, checking each rendering against the reader before display. Both readings of the example recover king helps pilot and pilot guards princess. Teaching the active sentence and asking who guards the princess returns Pilot. One undo removes both new facts.

The grammar's scope is deliberately visible. Lookup uses the fixed experiment dictionary, not the larger story index. The older teaching syntax retains its open naming conventions. Ambiguous attachment across different connectors remains unresolved. The tests measure controlled constructions, not comprehension of free English.
