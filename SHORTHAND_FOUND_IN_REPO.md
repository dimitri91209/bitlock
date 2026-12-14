# Shorthand Found in Repository (`Core Rule 4` Ledger)

Tracked ledger of non-descriptive shorthand, internal nicknames, numbered subformat names, and single-letter non-loop identifiers encountered while working in the repository.

## How Agents Must Use This File
- **New code:** Always use plain-English, descriptive names for functions, variables, struct fields, types, constants, shaders, filenames, docstrings, and comments (`Core Rule 4`).
- **Existing legacy shorthand:** Do **not** introduce half-way compatibility aliases (`pub use Old as New`, `#define OLD NEW`) or partial mid-task renames when editing surrounding code. Instead, append a row below with the exact `file:line`, what the shorthand is used for, and the proposed descriptive replacement so it can be cleaned up cleanly in dedicated naming sweeps.
- **When cleaned up:** Remove the resolved row (git history tracks the diff).

| Shorthand | Location (`file:line`) | Used For | Proposed Descriptive Name |
| :--- | :--- | :--- | :--- |
| *(None currently logged)* | — | — | — |
