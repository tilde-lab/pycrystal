## 1. OpenSpec scaffolding

- [x] 1.1 Initialize OpenSpec for OpenCode (`openspec init --tools opencode`)
- [x] 1.2 Author the change artifacts (this proposal, spec and tasks)

## 2. Feature

- [x] 2.1 Restore the `@<exponent>` / `@<exponent:step>` emission in `PGTF.crystal_input`, replacing the exponent column only
- [x] 2.2 Make the history snapshots of `Basis` deep, so that `undo()` reverts the in-place marking operations as well
- [x] 2.3 Document the marking semantics in the docstrings of `PGTF`, `mark4opt`, `unmark` and `add4opt`, noting that the directives target the external optimization drivers, not CRYSTAL

## 3. Tests

- [x] 3.1 Marking by cutoff with a step limit (def2-TZVP O): three directives, plain exponents elsewhere
- [x] 3.2 Marking by values without a step limit (6-31G C): directive followed by two sp coefficients
- [x] 3.3 Unmarking and undo restore plain exponents
- [x] 3.4 Sticky step limits: seeded by add4opt, persisting across unmarking
- [x] 3.5 Full pipeline: decontract, add diffuse shells with a step limit, mark
- [x] 3.6 Gaussian94 output isolation and round trip of a marked basis set

## 4. Validation

- [x] 4.1 `python -m pytest pycrystal/tests/test_gaussian_basis.py -q` green
- [x] 4.2 `openspec validate exponent-optimization-marking --strict`
- [x] 4.3 `python -m flake8 --select=E7,E9,F,W291,W292,E111,E112,E127` clean on the files touched (output.py and basis_library.py carry pre-existing issues out of scope here)
- [x] 4.4 Create AGENTS.md for the coding agents, repeating nothing from README.md
- [x] 4.5 `openspec archive exponent-optimization-marking --yes`
