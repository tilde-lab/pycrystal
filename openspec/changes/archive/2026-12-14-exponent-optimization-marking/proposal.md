## Why

The basis set optimization toolkit of `pycrystal` (Basis.mark4opt, Basis.unmark,
Basis.add4opt with step limits, Basis.decontract, Basis.undo) has been inert
since the initial import of the module in 2010: the emission of the exponent
optimization directives in `PGTF.crystal_input` existed only as commented-out
code, so the marks set by the toolkit never affected any generated input, and
the commented code was dropped in the refactoring of 2025. This change
completes the original intent.

Note that CRYSTAL itself up to version 23 could not optimize the basis set: the
directives emitted are not read by the CRYSTAL code, but by the external
optimization drivers of the CRYSTAL ecosystem, which vary the marked exponents
stepwise and regenerate the input.

## What Changes

- `PGTF.crystal_input` emits the exponent of a primitive marked for
  optimization as the `@<exponent>` directive, or `@<exponent:step>` when a
  step limit is attached to the primitive; the directive replaces the
  exponent column only, the contraction coefficients and the powers of r
  are emitted as usual
- the step limits are sticky: attached by `add4opt(lim=...)` at the creation
  of new shells or by `mark4opt(limit=...)` at marking, they persist across
  `unmark()`, which only clears the marks
- the history snapshots of `Basis` are deep, so that `undo()` reverts the
  in-place marking operations as well, one operation at a time
- the Gaussian94 output never contains the directives
- the docstrings of the toolkit document the semantics
- tests cover the emission, the unmarking, the undo, the sticky step limits,
  and the full optimization pipeline (decontract, add diffuse shells, mark)
- the OpenSpec workflow is introduced into the repository, and the AGENTS.md
  instructions for coding agents are created

## Capabilities

### New Capabilities
- `basis-set-optimization`: emission of the exponent optimization directives
  in the CRYSTAL basis set input, as consumed by the external optimization
  drivers

### Modified Capabilities

None.

## Impact

- the public behavior of `pycrystal.gaussian_basis` is extended: the basis
  sets with marked exponents now render differently in the CRYSTAL input
- no breaking changes: unmarked basis sets render byte-identically, since
  the marks default to off
- CRYSTAL never sees the directives unless an external driver resolves them,
  so the inputs for plain CRYSTAL runs are unaffected
