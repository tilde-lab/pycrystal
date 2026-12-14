# basis-set-optimization Specification

## Purpose
TBD - created by archiving change exponent-optimization-marking. Update Purpose after archive.
## Requirements
### Requirement: Optimization directive emission
The system SHALL emit, in the CRYSTAL basis set input, the exponent of a
primitive function marked for optimization as the directive `@<exponent>`,
or `@<exponent:step>` when a step limit is attached to the primitive. The
directive replaces the exponent column only: the contraction coefficients
and the powers of r follow as usual. The directives are read by the external
optimization drivers, not by CRYSTAL itself.

#### Scenario: Marked by cutoff with a step limit
- **WHEN** the exponents of the uncontracted shells below a cutoff are marked with a step limit, as in `mark4opt(cutoff=0.5, limit=0.01)` applied to the def2-TZVP oxygen basis set
- **THEN** every marked exponent appears as `@<exponent:0.01000>` and every unmarked exponent remains a plain number

#### Scenario: Marked by values without a step limit
- **WHEN** the exponents matching the given values are marked without a step limit, as in `mark4opt(values=[0.1687144])` applied to the 6-31G carbon basis set
- **THEN** the marked exponent appears as `@<exponent>` with no step

#### Scenario: sp primitive functions
- **WHEN** a marked primitive belongs to an sp shell
- **THEN** the directive is followed by the two contraction coefficients

### Requirement: Unmarking and undo
The system SHALL stop emitting the directives once the shells are unmarked,
and SHALL restore the previous state of the basis set on undo.

#### Scenario: Unmarking
- **WHEN** the shells marked by mark4opt are unmarked with `unmark()`
- **THEN** no directives remain in the CRYSTAL basis set input

#### Scenario: Undo
- **WHEN** `undo()` is called after the marking
- **THEN** the CRYSTAL basis set input of the basis set state preceding the marking is restored

### Requirement: Sticky step limits
The system SHALL keep a step limit attached to a primitive until another
limit is attached to it, so that the limits set by `add4opt(lim=...)`
survive a subsequent marking without a limit, and the unmarking does not
detach them.

#### Scenario: Step limit seeded by add4opt
- **WHEN** new diffuse shells are added with a step limit, as in `add4opt(down=True, lim=0.001)`, and the shells are then marked without one
- **THEN** the directives of the new shells carry the seeded step

#### Scenario: Step limit persists across unmarking
- **WHEN** the shells are marked with a step limit, unmarked, and marked again without one
- **THEN** the emitted directives carry the same step as before the unmarking

### Requirement: Gaussian94 output isolation
The system SHALL NOT include the optimization directives in the Gaussian94
output, which always carries plain exponents.

#### Scenario: Round trip of a marked basis set
- **WHEN** a basis set with marked exponents is rendered in the Gaussian94 format and parsed back
- **THEN** the directives are absent from the Gaussian94 text and from the CRYSTAL input of the reparsed basis set

