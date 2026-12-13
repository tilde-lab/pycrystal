#!/usr/bin/env python
"""
End-to-end randomized testing of the CRYSTAL basis set input generation
in pycrystal against the Basis Set Exchange (BSE) reference.

For a number of trials a chemical element is picked at random, then a
basis set supporting it is picked at random as well. The chosen basis set
is downloaded from https://www.basissetexchange.org in two formats:

- Gaussian94, which is processed locally: the data are parsed and the
  CRYSTAL input generated (see download_bse and BasisSet.crystal_input);
- CRYSTAL, which serves as the reference.

The two inputs are then compared record by record. The only expected
difference is the electron occupation (CHE) field of the shells: the
reference always writes zeros there, while pycrystal computes the actual
electronic configuration of the atom (summed up and checked separately).

Some randomly chosen pairs are known to be incomparable and get skipped:

- the data contain h or i shells, or no orbital basis at all: CRYSTAL
  cannot handle these, and pycrystal reports that explicitly;
- the reference is unavailable: for example, the CRYSTAL format of the
  Basis Set Exchange does not support ECPs with projectors beyond g.

The elements are limited to Z = 1...98, since the CRYSTAL format of the
Basis Set Exchange provides no data for heavier elements.

Usage:
    python -m pycrystal.tests.bse_random_check --trials 25 --seed 42
    python -m pycrystal.tests.bse_random_check --element Mo --basis def2-tzvp
"""
import argparse
import difflib
import os
import random
import sys
import time
from urllib.parse import quote

if __package__ in (None, ''):
    # executed by file path: make sure the working copy of the package wins
    sys.path.insert(0, os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))))

import requests
from ase.data import chemical_symbols
from pyparsing import ParseBaseException

from pycrystal import download_bse
from pycrystal.gaussian_basis import BSE_URL

METADATA_URL = '%s/api/metadata/' % BSE_URL
MAX_ATOMIC_NUMBER = 98  # NB the CRYSTAL format of the Basis Set Exchange skips heavier elements
TOLERANCE = 1e-6        # NB the Gaussian94 format may round the numbers slightly

VERDICTS = ('ok', 'skipped', 'warning', 'failed', 'error')


def download_metadata(session):
    response = session.get(METADATA_URL)
    response.raise_for_status()
    return response.json()


def collect_candidates(metadata, wanted_basis=None):
    """
    Which basis sets (their names, in a stable order) support which
    elements, as follows from the metadata of the Basis Set Exchange.
    Random trials consider the orbital basis sets only, while an
    explicitly requested basis set is accepted whatever its role
    """
    candidates = {}

    for name, data in sorted(metadata.items()):
        if wanted_basis is None and data.get('role') != 'orbital':
            continue
        if wanted_basis is not None and name != wanted_basis:
            continue

        version = data.get('latest_version')
        elements = data.get('versions', {}).get(version, {}).get('elements', [])
        for element in elements:
            try:
                z = int(element)
            except (TypeError, ValueError):
                continue
            if 1 <= z <= MAX_ATOMIC_NUMBER:
                candidates.setdefault(z, []).append(name)

    return candidates


def download_crystal_reference(name, z, version, session):
    """
    Download the CRYSTAL format of the basis set, which serves as the
    reference. Returns the text, or a message explaining the failure
    """
    url = '%s/api/basis/%s/format/crystal/' % (BSE_URL, quote(name))
    response = session.get(url, params={'elements': str(z), 'version': version})

    if not response.ok:
        try:
            message = response.json().get('message', '')
        except ValueError:
            message = ''
        if message == 'electron_shells':
            # a KeyError in the CRYSTAL writer of the Basis Set Exchange,
            # meaning the element has no orbital shells in this data
            message = 'the data contain no orbital shells for this element'
        return None, message or response.reason

    return response.text, None


def parse_crystal_input(text):
    """
    Parse a CRYSTAL basis set input into a flat list of records, so that
    two inputs become comparable. The records are ('atom', ...), ('input',),
    ('ecp counts', ...), ('ecp term', ...), ('shell', ...) and
    ('primitive', ...), in the order of appearance
    """
    records = []
    mode = None

    for line in text.splitlines():
        tokens = line.split()
        if not tokens or tokens[0].startswith('!') or tokens[0].startswith('*'):
            continue

        if tokens == ['INPUT']:
            mode = 'ecp counts'
            records.append(('input',))
            continue

        try:
            numbers = [float(token.replace('D', 'E').replace('d', 'e')) for token in tokens]
        except ValueError:
            continue

        if mode == 'ecp counts':
            records.append(('ecp counts',) + tuple(numbers))
            mode = 'ecp terms'
        elif mode == 'ecp terms':
            if len(numbers) >= 5:
                records.append(('shell',) + tuple(numbers))
                mode = 'shells'
            else:
                records.append(('ecp term',) + tuple(numbers))
        elif len(numbers) == 2 and all(number.is_integer() for number in numbers):
            if not records:
                records.append(('atom', int(numbers[0]), int(numbers[1])))
            elif int(numbers[0]) != 99:
                # a primitive which just happens to look like an integer pair
                records.append(('primitive',) + tuple(numbers))
            # the 99 0 end-of-input marker is dropped: pycrystal does not produce it
        elif len(numbers) >= 5:
            records.append(('shell',) + tuple(numbers))
            mode = 'shells'
        else:
            records.append(('primitive',) + tuple(numbers))

    return records


def compare_with_reference(records, reference, tolerance):
    """
    Compare the records of two CRYSTAL inputs. The electron occupation
    number of the shells (CHE, the fifth field) is ignored, since the
    reference always writes zeros there. Returns the differences found
    """
    if len(records) != len(reference):
        for number, (ours, theirs) in enumerate(zip(records, reference), start=1):
            if ours != theirs:
                return ['number of records differs (%d vs %d), first at %d: %s vs %s'
                        % (len(records), len(reference), number, ours[0], theirs[0])]
        return ['number of records differs (%d vs %d)' % (len(records), len(reference))]

    differences = []

    for number, (ours, theirs) in enumerate(zip(records, reference), start=1):
        if ours[0] != theirs[0] or len(ours) != len(theirs):
            differences.append('record %d: %s vs %s' % (number, ours[0], theirs[0]))
            continue

        if ours[0] == 'shell':
            if ours[1:4] != theirs[1:4]:
                differences.append('shell %d: %s vs %s' % (number, ours[1:4], theirs[1:4]))
            if abs(ours[5] - theirs[5]) > tolerance * max(1.0, abs(theirs[5])):
                differences.append('shell %d scale: %s vs %s' % (number, ours[5], theirs[5]))
            continue

        for ours_number, theirs_number in zip(ours[1:], theirs[1:]):
            if abs(ours_number - theirs_number) > tolerance * max(1.0, abs(theirs_number)):
                differences.append('record %d (%s): %s vs %s'
                                   % (number, ours[0], ours[1:], theirs[1:]))
                break

    return differences


def process_pair(z, name, version, session, tolerance):
    """
    Process one (element, basis set) pair end to end. Returns the
    (verdict, message) pair, the verdict being one of the VERDICTS
    """
    try:
        basis_set, = download_bse(name, [z], version=version)
    except ParseBaseException:
        return 'skipped', 'the data contain no orbital basis set'
    except AssertionError as error:
        if 'not supported by CRYSTAL' in str(error):
            return 'skipped', str(error)
        return 'error', 'unexpected error while parsing: %s' % error
    except (requests.exceptions.RequestException, RuntimeError) as error:
        return 'error', 'unable to download the Gaussian94 data: %s' % error

    reference, reason = download_crystal_reference(name, z, version, session)
    if reference is None:
        return 'skipped', 'no CRYSTAL reference available: %s' % reason

    produced = basis_set.crystal_input()
    differences = compare_with_reference(parse_crystal_input(produced),
                                        parse_crystal_input(reference), tolerance)
    if differences:
        return 'failed', '; '.join(differences)

    # the shell occupation numbers computed by pycrystal must sum up to
    # the (effective) nuclear charge, unlike the zeros of the reference
    expected = basis_set.ecp.z_eff if basis_set.ecp else basis_set.atomic_number
    if abs(basis_set.basis.electrons - expected) > 1e-9:
        present = sorted(set(gtf.shell_type for gtf in basis_set.basis.gtfs))
        return 'warning', 'shell occupations sum up to %s instead of %s: ' \
               'the basis set offers shells of types %s only' \
               % (basis_set.basis.electrons, expected, present)

    description = '%d shells' % len(basis_set.basis.gtfs)
    if basis_set.ecp:
        description += ', ECP of %d core electrons' % basis_set.ecp.core
    return 'ok', description


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Randomized end-to-end testing of pycrystal against the Basis Set Exchange')
    parser.add_argument('--trials', metavar='N', type=int, default=None,
                        help='number of trials, 25 by default, or 1 when both '
                             'the element and the basis set are fixed')
    parser.add_argument('--seed', metavar='N', type=int, default=None,
                        help='random seed, picked and printed by default')
    parser.add_argument('--element', metavar='X', type=str, default=None,
                        help='fix the element: a chemical symbol or an atomic number')
    parser.add_argument('--basis', metavar='X', type=str, default=None,
                        help='fix the basis set, as named by the Basis Set Exchange')
    parser.add_argument('--tolerance', metavar='X', type=float, default=TOLERANCE,
                        help='numeric tolerance of the comparison, %g by default' % TOLERANCE)
    parser.add_argument('--delay', metavar='S', type=float, default=0.3,
                        help='politeness delay between the trials, 0.3 s by default')
    args = parser.parse_args(argv)

    if args.trials is None:
        args.trials = 1 if args.element is not None and args.basis is not None else 25

    seed = args.seed if args.seed is not None else random.randrange(2 ** 30)
    rng = random.Random(seed)

    try:
        metadata = download_metadata(requests.Session())
    except requests.exceptions.RequestException as error:
        print('Unable to reach the Basis Set Exchange: %s' % error)
        return 2

    if args.basis is not None and args.basis not in metadata:
        similar = difflib.get_close_matches(args.basis, metadata, n=3, cutoff=0.5)
        parser.error('unknown basis set %s of the Basis Set Exchange%s'
                     % (args.basis, ', did you mean: %s?' % ', '.join(similar) if similar else ''))

    candidates = collect_candidates(metadata, wanted_basis=args.basis)

    if args.basis is not None and not candidates:
        parser.error('the basis set %s covers no elements testable in the CRYSTAL '
                     'format, which is limited to Z = 1...%d' % (args.basis, MAX_ATOMIC_NUMBER))

    wanted = None
    if args.element is not None:
        if args.element.isdigit():
            wanted = int(args.element)
            if wanted < 1 or wanted >= len(chemical_symbols):
                parser.error('unknown atomic number %s' % args.element)
        else:
            if args.element.title() not in chemical_symbols:
                parser.error('unknown chemical symbol %s' % args.element)
            wanted = chemical_symbols.index(args.element.title())

        if args.basis is not None:
            data = metadata[args.basis]
            supported = data.get('versions', {}).get(data.get('latest_version'), {}).get('elements', [])
            if str(wanted) not in supported:
                parser.error('the basis set %s does not support %s (Z = %d)'
                             % (args.basis, args.element, wanted))
        elif wanted not in candidates:
            parser.error('no orbital basis sets of the Basis Set Exchange for %s' % args.element)

        if wanted > MAX_ATOMIC_NUMBER:
            parser.error('%s (Z = %d) cannot be tested: the CRYSTAL format of the '
                         'Basis Set Exchange covers the elements up to %s (Z = %d) only'
                         % (chemical_symbols[wanted], wanted,
                            chemical_symbols[MAX_ATOMIC_NUMBER], MAX_ATOMIC_NUMBER))

    print('Randomized testing of pycrystal against the Basis Set Exchange')
    print('Trials: %d, seed: %d' % (args.trials, seed))
    print()

    verdicts = dict((verdict, 0) for verdict in VERDICTS)
    session = requests.Session()

    for trial in range(1, args.trials + 1):
        z = wanted if wanted is not None else rng.choice(sorted(candidates))
        name = rng.choice(candidates[z])
        version = metadata[name]['latest_version']

        verdict, message = process_pair(z, name, version, session, args.tolerance)
        verdicts[verdict] += 1

        print('  [%2d] Z=%3d %-2s %-24s (version %s): %s, %s'
              % (trial, z, chemical_symbols[z], name, version, verdict.upper(), message))
        if args.delay and trial < args.trials:
            time.sleep(args.delay)

    print()
    print('Summary: %d OK, %d skipped, %d warnings, %d failed, %d errors' % (
        verdicts['ok'], verdicts['skipped'], verdicts['warning'],
        verdicts['failed'], verdicts['error']))

    return 1 if verdicts['failed'] or verdicts['error'] else 0


if __name__ == '__main__':
    sys.exit(main())
