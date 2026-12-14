# Project memory

Persistent knowledge for future agent sessions on this codebase. Keep entries factual and concise; update rather than duplicate. Never record dates in entries. Never git-commit yourself unless explicitly asked.

## Repository map

- `pycrystal/output.py` — `CRYSTOUT`, the CRYSTAL output log parser
- `pycrystal/gaussian_basis.py` — Gaussian94 basis sets (including the Basis Set Exchange data) converted into CRYSTAL input: the `PGTF`, `GTF`, `ECP`, `Basis` and `BasisSet` classes, `parse_bs`, `download_bse` and the electron bookkeeping (`get_electrons`, `occupy_shell`)
- `pycrystal/basis_library.py` — scraper for the basis set library at the CRYSTAL website
- `pycrystal/tests/` — pytest suite with the `bse_*.g94` fixtures in `data/`, and `bse_random_check.py`, the randomized end-to-end testing tool
- `setup.py`, `requirements.txt` — packaging; Python >= 3.6, `pyparsing >= 3.0`
- `openspec/` — living specifications and change proposals
- `papers/`, `cmp_unito_crystal_parsers.py` — auxiliary research and legacy material, avoid touching
- the repository root might carry personal and deploy debris as per `.gitignore`, never commit it

## Commands

The tests of the basis set utilities, always green:

    python -m pytest pycrystal/tests/test_gaussian_basis.py -q

The full suite carries 9 pre-existing failures in `test_output_parser.py`
(environment-related, they reproduce on the pristine master): do not treat
them as regressions and do not fix them silently as a side effect:

    python -m pytest pycrystal/tests/ -q

Lint of the files changed (the repository has no flake8 configuration;
the selection below is the enforced standard, lines up to ~99 characters
are accepted):

    python -m flake8 --select=E7,E9,F,W291,W292,E111,E112,E127 <files>

Any change to the basis set output must pass a randomized batch against
the Basis Set Exchange (live network, the offline trials are skipped
gracefully; exit code 1 means real mismatches):

    python -m pycrystal.tests.bse_random_check --trials 25 --seed 42
    python -m pycrystal.tests.bse_random_check --element Mo --basis def2-tzvp

## Code conventions

- `%` string formatting, no f-strings; 4-space indentation
- user input and data errors are raised as asserts with `Oops!`-style messages
- `logger = logging.getLogger(__name__)` at the module level, never `logging.basicConfig`
- the `__init__` docstrings enumerate the parameters as `- name - description`
- pyparsing 3 API only (`parse_string`, `set_parse_action`, `one_of`), raw strings for the regular expressions

## Domain invariants of pycrystal/gaussian_basis.py

- CRYSTAL shell types: 0 = s, 1 = sp, 2 = p, 3 = d, 4 = f, 5 = g; the shells beyond g (h, i) are refused explicitly
- ECP input: the `INPUT` block holds the effective charge and 6 numbers of gaussian terms, the component of the maximum angular momentum first, then the projectors in the order l = 0, 1, ...; the powers of r are written decreased by 2; the atom header carries 200 + Z
- the shell occupation numbers (CHE) must sum up to the effective charge: the Basis Set Exchange reference writes zeros there, pycrystal computes the actual electronic configuration
- the CRYSTAL format of the Basis Set Exchange covers the elements up to Cf (Z = 98) only
- up to CRYSTAL23, the basis set optimization was not supported: the `@<exponent>` and `@<exponent:step>` directives emitted for the exponents marked by `mark4opt` target the external optimization drivers; the step limits are sticky (attached by `add4opt(lim=...)` or `mark4opt(limit=...)`, they persist across `unmark()`), and the Gaussian94 output never contains the directives
- the exponents are printed with `%20.12f`, the shell headers as `0 <type> <n> <CHE> <scale>`

## Test fixtures

The `pycrystal/tests/data/bse_*.g94` files are downloads of the Basis Set
Exchange (https://www.basissetexchange.org), to be regenerated as

    curl "https://www.basissetexchange.org/api/basis/<name>/format/gaussian94/?elements=<Z>&version=<V>"

and never edited by hand: the tests assert the exact CRYSTAL input strings
computed from them.

## OpenSpec workflow

The changes are proposed as `openspec/changes/<name>/` containing
`proposal.md`, `tasks.md` and the specification deltas in
`specs/<capability>/spec.md`, validated with

    openspec validate <name> --strict

and, once implemented and verified, archived with

    openspec archive <name> --yes

which merges the deltas into the living specifications under
`openspec/specs/`. Archiving is the standard completion step: no change
stays open. The `/opsx:*` slash commands and skills for this workflow live in `.opencode/`.
