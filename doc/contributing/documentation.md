# Contributing to the documentation

## Concept documentation

Concept documentation should explain how an idea or algorithm works, not
merely show how to call a function. Write each concept as a self-contained,
executable Python script under `doc/concepts`. Keep its imports, data setup,
explanation, and demonstration together so the script can be read and run on
its own.

Use the module-level docstring as the main explanation. The Python statements
should implement the workflow described there, and any plots should make the
explained inputs or outputs easier to understand. Keep the script runnable
from the repository root:

```sh
uv run --group doc python doc/concepts/<concept>.py
```

### Explain a concept in a reader-friendly order

Organize the explanation so a reader can connect the mathematical idea to
the program:

1. **Purpose and scope:** State what the concept computes or represents, why
   it is useful, and what the document will not cover.
2. **Input model:** Name the input data and define its representation. Explain
   symbols and assumptions before using them in formulas.
3. **Core rule:** Give the important operation or equation, then interpret
   each case in ordinary language.
4. **Algorithm flow:** Describe initialization, propagation or iteration,
   stopping conditions, and how each output is produced.
5. **Output interpretation:** Distinguish the meaning of each output; do not
   conflate a value map with a distance, cost, or label map.
6. **Worked example:** Use small, concrete values to show how the core rule
   changes (or preserves) a value and how that affects the result.
7. **Implementation notes and limits:** Include details needed to understand
   this implementation, but do not claim guarantees that the code does not
   establish. Keep data-structure internals brief unless they are essential
   to the concept.
8. **Further reading:** Cite the relevant source and include its DOI when
   available.