"""
Set of utilities for Gaussian type orbital (GTO) basis sets.
Basis sets in Gaussian94 format are parsed into BasisSet objects, which can
then generate CRYSTAL input (see BasisSet.crystal_input). In particular,
basis sets of the Basis Set Exchange library https://www.basissetexchange.org
are supported, and can be fetched and parsed online, see download_bse
"""
import copy
import logging
import math
from pprint import pformat
from urllib.parse import quote

import requests
from pyparsing import (
    LineEnd, Regex, alphas, Word, CaselessKeyword, Literal, Group, OneOrMore,
    Optional, SkipTo, one_of
)
from ase.data import chemical_symbols, atomic_numbers


logger = logging.getLogger(__name__)

BSE_URL = 'https://www.basissetexchange.org'

# CRYSTAL shell types: 0 = s, 1 = sp, 2 = p, 3 = d, 4 = f, 5 = g
shell_types = {
    'S': 0,
    'SP': 1,
    'P': 2,
    'D': 3,
    'F': 4,
    'G': 5,
}

shell_labels = dict((code, label) for label, code in shell_types.items())

# true angular momenta of ECP components
ecp_types = {
    'S': 0,
    'P': 1,
    'D': 2,
    'F': 3,
    'G': 4,
    'H': 5,
}

ecp_labels = dict((code, label) for label, code in ecp_types.items())

# maximum number of electrons per shell type, used when the occupation
# of every shell is given explicitly, one pool of electrons per shell type
shell_capacities = {
    0: 2,
    1: 8,
    2: 6,
    3: 10,
    4: 14,
    5: 18,
}

# pools of electrons (s, sp, p, d, f) contributing to a shell when
# the occupations are distributed automatically: an sp shell
# collects s- and p-electrons together
shell_populations = {
    0: ((0, 2),),
    1: ((0, 2), (2, 6)),
    2: ((2, 6),),
    3: ((3, 10),),
    4: ((4, 14),),
    5: (),
}


def get_electrons(charge, core=0):
    """
    Distribution of electrons per s, sp, p, d and f shells for a given
    (effective) nuclear charge, with the given number of core electrons
    removed, after the order of shell filling known from textbooks.

    Returns a list of 5 numbers: [s, sp, p, d, f].
    """
    electrons = [0, 0, 0, 0, 0]  # the sp shell is included
    electrons_core = [0, 0, 0, 0, 0]

    capacities = {0: 2, 1: 0, 2: 6, 3: 10, 4: 14}  # '1' stands for the sp shell

    fill_z = [  # order of shell filling
        (0, '1s'), (0, '2s'), (1, '2p'), (0, '3s'), (1, '3p'), (0, '4s'), (2, '3d'),
        (1, '4p'), (0, '5s'), (2, '4d'), (1, '5p'), (0, '6s'), (3, '4f'), (2, '5d'),
        (1, '6p'), (0, '7s'), (3, '5f'), (2, '6d'), (1, '7p'), (0, '8s'),
    ]

    fill_core = [  # order of core shell removal
        (0, '1s'), (0, '2s'), (1, '2p'), (0, '3s'), (1, '3p'), (2, '3d'), (0, '4s'),
        (1, '4p'), (2, '4d'), (3, '4f'), (0, '5s'), (1, '5p'), (2, '5d'), (3, '5f'),
        (0, '6s'), (1, '6p'), (2, '6d'), (0, '7s'), (1, '7p'), (0, '8s'),
    ]

    def fill(remaining, angular_momentum):
        # put as many electrons into the shell of the given angular momentum as it can take
        if angular_momentum > 0:
            angular_momentum += 1
        nelec = capacities[angular_momentum]
        if remaining >= nelec:
            electrons[angular_momentum] += nelec
        elif remaining > 0:
            electrons[angular_momentum] += remaining
            nelec = remaining
        else:
            nelec = 0
        return remaining - nelec

    def remove(remaining_core, angular_momentum):
        # remove core electrons from the shell of the given angular momentum
        if angular_momentum > 0:
            angular_momentum += 1
        nelec = capacities[angular_momentum]
        if remaining_core > 0:
            if remaining_core >= nelec:
                electrons_core[angular_momentum] += nelec
                electrons[angular_momentum] -= nelec
            else:
                nelec = remaining_core
                electrons_core[angular_momentum] += nelec
                electrons[angular_momentum] -= nelec
            remaining_core -= nelec
        return remaining_core

    remaining = charge  # the electrons are distributed, and this number decreases
    remaining_core = core

    for (angular_momentum, shell) in fill_z:
        remaining = fill(remaining, angular_momentum)
        logger.debug('(all electron) %s: %s', shell, electrons)

    # fix some cases for half-filled d- and f-shells

    if electrons[3] % 10 in (4, 9):
        electrons[0] -= 1
        electrons[3] += 1
    if electrons[4] % 14 in (6, 13):
        electrons[0] -= 1
        electrons[4] += 1

    for (angular_momentum, shell) in fill_core:
        remaining_core = remove(remaining_core, angular_momentum)
        logger.debug('(core) %s: %s %s', shell, electrons, electrons_core)

    logger.debug('electrons_core: %s', electrons_core)
    logger.debug('electrons: %s', electrons)
    return electrons


def occupy_shell(shell_type, pools):
    """
    Number of electrons to attribute to a shell of the given CRYSTAL
    shell type, consuming the pools of electrons (see get_electrons).
    """
    if pools[1]:
        # the occupation of every shell is given explicitly,
        # one pool of electrons per shell type
        taken = min(shell_capacities[shell_type], pools[shell_type])
        pools[shell_type] -= taken
        return taken

    taken = 0
    for pool, capacity in shell_populations.get(shell_type, ()):
        chunk = min(capacity, pools[pool])
        pools[pool] -= chunk
        taken += chunk
    return taken


def convert_number(string, location, tokens):
    # number token post-processor: accept Fortran exponent notation
    token = tokens[0]
    try:
        return int(token)
    except ValueError:
        return float(token.replace('d', 'e').replace('D', 'E'))


def upcase_tokens(string, location, tokens):
    # upper case the matched tokens
    return [token.upper() for token in tokens]


# Basic tokens

end_of_line = LineEnd().suppress()

number = Regex(r'[-+]?(?:(?:\d+(?:\.\d*)?)|(?:\.\d+))(?:[eEdD][-+]?\d+)?')
number.set_parse_action(convert_number)

comment = (Literal('!') + SkipTo(end_of_line)).suppress()
element_symbol = Word(alphas).set_parse_action(upcase_tokens)
end_of_basis_set = Word('*').suppress()

# Basis set grammar, Gaussian94 format

shell_label = one_of('S P D F G H I', caseless=True).set_parse_action(upcase_tokens)
sp_shell_label = CaselessKeyword('SP').set_parse_action(upcase_tokens)

shell = Group(shell_label + number + number)  # label, number of primitives, scale factor
shell_sp = Group(sp_shell_label + number + number)

primitive = Group(number + number)  # exponent and contraction coefficient
primitive_sp = Group(number + number + number)  # exponent and s/p contraction coefficients

shell_block = Group(shell + OneOrMore(primitive))
shell_block_sp = Group(shell_sp + OneOrMore(primitive_sp))

basis_set = Group(element_symbol('element') + number.suppress()
                  + OneOrMore(shell_block | shell_block_sp)('shells')
                  + Optional(end_of_basis_set))

ecp_component = Group(number + OneOrMore(Group(number + number + number)))

ecp = Group(element_symbol('element') + number.suppress()
            + SkipTo(number).suppress()  # skip the -ECP marker
            + number('lmax') + number('core')
            + OneOrMore(end_of_line + SkipTo(end_of_line).suppress()
                        + ecp_component)('components'))

grammar = Optional(OneOrMore(comment)) + Optional(end_of_basis_set) \
    + Group(OneOrMore(basis_set)) + Optional(OneOrMore(comment)) \
    + Optional(Group(OneOrMore(ecp)))


class PGTF(object):
    """
    Primitive Gaussian type function
    """

    def __init__(self, exponent, coefficients, r_power=None, lim=None):
        """
        exponent - gaussian exponent
        coefficients - contraction coefficient(s): two for sp shells
        r_power - power of r (ECP components only)
        lim - step limit of the exponent optimization, emitted as
              @<exponent:step> once the exponent is marked (see mark4opt)
        """
        self.exponent = exponent

        if isinstance(coefficients, float):
            self.coefficients = [coefficients]
        elif isinstance(coefficients, (list, tuple)):
            self.coefficients = list(coefficients)
        else:
            raise RuntimeError('Contraction coefficients must be a float or a list!')

        self.r_power = r_power
        self.opt = False
        self.lim = lim

    def __repr__(self):
        output = []

        if self.r_power is not None:
            output.append(self.r_power)

        output.append(self.exponent)
        output.extend(self.coefficients)

        return pformat(output)

    def crystal_input(self):
        if self.opt:
            # NB CRYSTAL23 optimizes the basis set via * and OPTBASIS/ENDBO keywords
            if self.lim:
                output = '%20s' % ('@<%.10f:%.5f>' % (self.exponent, self.lim))
            else:
                output = '%20s' % ('@<%.10f>' % self.exponent)
        else:
            output = '%20.12f' % self.exponent

        if len(self.coefficients) == 2:
            output += '%20.12f%20.12f' % (self.coefficients[0], self.coefficients[1])
        elif len(self.coefficients) == 1:
            output += '%20.12f' % self.coefficients[0]
        else:
            raise RuntimeError('Only s/p and sp primitive functions are supported!')

        if self.r_power is not None:
            # NB: CRYSTAL expects the power of r decreased by 2
            output += '%10d' % (self.r_power - 2)

        return output

    def gaussian_input(self):
        output = ''

        if self.r_power is not None:
            output += '%10d' % self.r_power

        output += '%20.12f' % self.exponent

        if len(self.coefficients) == 2:
            output += '%20.12f%20.12f' % (self.coefficients[0], self.coefficients[1])
        elif len(self.coefficients) == 1:
            output += '%20.12f' % self.coefficients[0]
        else:
            raise RuntimeError('Only s/p and sp primitive functions are supported!')

        return output


class GTF(object):
    """
    Gaussian type function: a shell of the basis set
    """

    def __init__(self, shell_type, pgtfs, scale=1.0, ecp=False, nelec=0.0):
        """
        shell_type - CRYSTAL shell type for orbital shells (see shell_types),
                     or the true angular momentum for ECP components
        pgtfs - primitive functions of the shell
        scale - scale factor
        ecp - whether this shell is an ECP component
        nelec - number of electrons in the shell, if known
        """
        self.shell_type = shell_type
        self.pgtfs = pgtfs
        self.scale = scale
        self.ecp = ecp
        self.nelec = nelec

    def __repr__(self):
        if self.ecp:
            output = self.pgtfs
        else:
            output = [self.scale, self.pgtfs]

        return pformat(output)

    def crystal_input(self, nelec=0):
        output = ''

        if not self.ecp:
            output = '0 %d %d %.1f %.2f\n' % (self.shell_type, len(self.pgtfs),
                                              self.nelec or nelec, self.scale)

        for pgtf in self.pgtfs:
            output += pgtf.crystal_input() + '\n'

        return output.rstrip()

    def gaussian_input(self):
        output = ''

        if not self.ecp:
            output = '%s%5d%10.2f\n' % (shell_labels[self.shell_type],
                                        len(self.pgtfs), self.scale)

        for pgtf in self.pgtfs:
            output += pgtf.gaussian_input() + '\n'

        return output.rstrip()


class ECP(object):
    """
    Effective core potential
    """

    def __init__(self, lmax, core, z_eff, gtfs):
        """
        lmax - maximum angular momentum of the potential
        core - number of core electrons replaced
        z_eff - effective nuclear charge
        gtfs - components of the potential, the one with lmax first
        """
        self.lmax = lmax
        self.core = core
        self.z_eff = z_eff
        self.gtfs = gtfs

    def __repr__(self):
        output = {}

        for gtf in self.gtfs:
            if gtf.shell_type == self.lmax:
                label = ecp_labels[self.lmax]
            else:
                label = '%s-%s' % (ecp_labels[gtf.shell_type], ecp_labels[self.lmax])
            output.setdefault(label, []).append(gtf)

        return pformat(output)

    def crystal_input(self):
        if len(self.gtfs) > 6:
            raise RuntimeError('CRYSTAL supports ECPs with up to 6 components!')

        # CRYSTAL expects the numbers of gaussian terms for 6 components:
        # the local one first, then the projectors
        counts = [len(gtf.pgtfs) for gtf in self.gtfs]
        counts += [0] * (6 - len(counts))

        output = 'INPUT\n'
        output += ' '.join([str(self.z_eff)] + [str(count) for count in counts]) + '\n'

        for gtf in self.gtfs:
            output += gtf.crystal_input() + '\n'

        return output.rstrip()

    def gaussian_input(self):
        output = 'ECP%5d%5d\n' % (self.lmax, self.core)

        for gtf in self.gtfs:
            if gtf.shell_type == self.lmax:
                output += '%s POTENTIAL\n' % ecp_labels[self.lmax]
            else:
                output += '%s-%s POTENTIAL\n' % (ecp_labels[gtf.shell_type],
                                                 ecp_labels[self.lmax])

            output += '%d\n' % len(gtf.pgtfs)
            output += gtf.gaussian_input() + '\n'

        return output


class Basis(object):
    """
    Basis set of an atom: a sequence of shells
    """

    def __init__(self, gtfs):
        self.gtfs = gtfs
        self.electrons = 0
        self.history = []

    def __repr__(self):
        output = {}

        for gtf in self.gtfs:
            output.setdefault(shell_labels[gtf.shell_type], []).append(gtf)

        return pformat(output)

    def undo(self):
        if self.history:
            self.gtfs = self.history.pop(-1)

        return self

    def add2history(self):
        """
        Snapshot the current shells deeply, so that undo can revert
        the in-place operations, such as the marking, as well
        """
        self.history.append(copy.deepcopy(self.gtfs))

        return self

    def mark4opt(self, cutoff=1.0, values=None, limit=0.0):
        """
        Mark exponents of the uncontracted shells, either the ones listed
        in values or the ones below the cutoff, for optimization in
        CRYSTAL input: the marked exponents are then emitted as the
        @<exponent> directives, or @<exponent:step> when a step limit is
        given here or was attached earlier, e.g. by add4opt

        # NB CRYSTAL23 optimizes the basis set via * and OPTBASIS/ENDBO keywords
        """
        self.add2history()

        values = values or []
        wanted = ['%.2f' % value for value in values]

        for gtf in self.gtfs:
            if len(gtf.pgtfs) == 1:
                if values:
                    if '%.2f' % gtf.pgtfs[0].exponent in wanted:
                        gtf.pgtfs[0].opt = True
                        if limit:
                            gtf.pgtfs[0].lim = limit
                elif gtf.pgtfs[0].exponent <= cutoff:
                    gtf.pgtfs[0].opt = True
                    if limit:
                        gtf.pgtfs[0].lim = limit

        return self

    def add4opt(self, up=False, down=False, exponent=0.1, n=1, shell_type=None, new=False, lim=None):
        """
        Add more uncontracted shells: more tight (up), more diffuse (down),
        or a brand new shell type (new)

        exponent - the exponent of the new shells, and also the lower
                   limit for the ones generated by down
        n - number of the shells to add
        shell_type - the type of the shells to modify, all of them by default
        lim - step limit of the exponent optimization, attached to the new
              shells and emitted as @<exponent:step> once they are marked
        """
        assert up or down or new, 'Either up, down or new option must be chosen!'

        self.add2history()
        shells = []
        grouped = {}

        for gtf in self.gtfs:
            grouped.setdefault(gtf.shell_type, []).append(gtf)

        if new:
            assert n == 1, 'Currently only n = 1 is supported!'
            assert shell_type not in set([gtf.shell_type for gtf in self.gtfs]), \
                'This shell type %d is already present, use up or down option!' % shell_type
            if lim:
                grouped[shell_type] = [GTF(shell_type, [PGTF(exponent, 1.0, lim=lim)])]
            else:
                grouped[shell_type] = [GTF(shell_type, [PGTF(exponent, 1.0)])]

        for current_type in sorted(grouped):
            if isinstance(shell_type, int) and shell_type != current_type:
                shells.extend(grouped[current_type])
                continue

            contracted = [gtf for gtf in grouped[current_type] if len(gtf.pgtfs) > 1]
            uncontracted = [gtf for gtf in grouped[current_type] if len(gtf.pgtfs) == 1]

            if up or down:
                if not uncontracted:
                    # no exponents to derive the new ones from
                    shells.extend(contracted)
                    continue

                exponents = [gtf.pgtfs[0].exponent for gtf in uncontracted]
                tmin, tmax = min(exponents), max(exponents)

                if up:
                    for step in range(n):
                        uncontracted.insert(0, GTF(current_type,
                                                   [PGTF(tmax * 2 * (step + 1), 1.0, lim=lim)]))
                if down:
                    for step in range(n):
                        new_exponent = tmin / (2.0 * (step + 1))
                        if new_exponent >= exponent:
                            uncontracted.append(GTF(current_type,
                                                   [PGTF(new_exponent, 1.0, lim=lim)]))

            shells.extend(contracted + uncontracted)

        self.gtfs = shells

        return self

    def unmark(self):
        """
        Unmark the exponents marked by mark4opt, so that they are emitted
        plainly again; the step limits attached to them persist
        """
        self.add2history()

        for gtf in self.gtfs:
            if len(gtf.pgtfs) == 1:
                gtf.pgtfs[0].opt = False

        return self

    def cutdiff(self, cutoff=0.1, savec=False, reverse=False, shell_type=None):
        """
        Remove diffuse (by default) or tight (reverse) functions below or
        above the exponent cutoff: whole uncontracted shells, or primitives
        only if savec
        """
        self.add2history()

        if reverse:
            keep = lambda exponent: exponent <= cutoff  # noqa: E731
        else:
            keep = lambda exponent: exponent >= cutoff  # noqa: E731

        shells = []

        if savec:
            # filter out primitives, saving the shells contracted
            for gtf in self.gtfs:
                pgtfs = [pgtf for pgtf in gtf.pgtfs if keep(pgtf.exponent)]
                if pgtfs:
                    gtf.pgtfs = pgtfs
                    shells.append(gtf)
        else:
            # remove whole uncontracted shells
            for gtf in self.gtfs:
                if len(gtf.pgtfs) > 1:
                    shells.append(gtf)
                elif shell_type is None:
                    if keep(gtf.pgtfs[0].exponent):
                        shells.append(gtf)
                elif gtf.shell_type != shell_type:
                    shells.append(gtf)
                elif keep(gtf.pgtfs[0].exponent):
                    shells.append(gtf)

        self.gtfs = shells

        return self

    def cutcoeff(self, order=2):
        """
        Remove primitives with too small or too large contraction
        coefficients, as compared to the given order of magnitude
        """
        self.add2history()

        shells = []

        for gtf in self.gtfs:
            if gtf.shell_type != 1 and len(gtf.pgtfs) > 1:
                pgtfs = [pgtf for pgtf in gtf.pgtfs
                         if math.fabs(math.log10(math.fabs(pgtf.coefficients[0]))) <= order]
                if pgtfs:
                    gtf.pgtfs = pgtfs
                    shells.append(gtf)
            else:
                shells.append(gtf)

        self.gtfs = shells

        return self

    def removedups(self):
        """
        Remove duplicated uncontracted shells, e.g. after convert2sp
        """
        self.add2history()

        shells = []
        grouped = {}

        for gtf in self.gtfs:
            assert len(gtf.pgtfs) == 1
            grouped.setdefault(gtf.shell_type, []).append(gtf)

        for shell_type in sorted(grouped):
            unique = []
            seen = set()

            for gtf in grouped[shell_type]:
                exponent = gtf.pgtfs[0].exponent
                if exponent not in seen:
                    seen.add(exponent)
                    unique.append(gtf)

            unique.sort(key=lambda gtf: gtf.pgtfs[0].exponent, reverse=True)
            shells.extend(unique)

        self.gtfs = shells

        return self

    def convert2sp(self):
        """
        Convert uncontracted s and p shells into sp shells
        """
        self.add2history()

        shells = []

        for gtf in self.gtfs:
            assert len(gtf.pgtfs) == 1
            if gtf.shell_type in (0, 2):
                gtf.pgtfs[0].coefficients = [1.0, 1.0]
                shells.append(GTF(1, gtf.pgtfs, gtf.scale, gtf.ecp))
            else:
                shells.append(gtf)

        self.gtfs = shells
        self.removedups()

        return self

    def decontract(self, shell_type=None, n=None, diff=None, skip=None, split=None):
        """
        Decontract the shells, fully or in part

        shell_type - decontract the shells of the given CRYSTAL shell type (see shell_types)
        n - decontract only the n-th shell of the type given
        diff - decontract only the shells containing primitives with exponents < diff
        skip - numbers of the shells (as in the input) to keep contracted
        split - extract primitives with exponents < split into shells of their own
        """
        self.add2history()
        shells = []
        same_type = [gtf for gtf in self.gtfs if gtf.shell_type == shell_type]

        def explode(gtf):
            return [GTF(gtf.shell_type, [PGTF(pgtf.exponent, [1.0] * len(pgtf.coefficients))],
                        gtf.scale, gtf.ecp) for pgtf in gtf.pgtfs]

        for number, gtf in enumerate(self.gtfs, start=1):
            if len(gtf.pgtfs) == 1:
                shells.append(gtf)

            elif shell_type is not None and n:
                if gtf.shell_type == shell_type and same_type.index(gtf) + 1 == n:
                    shells.extend(explode(gtf))
                else:
                    shells.append(gtf)

            elif diff:
                if [pgtf for pgtf in gtf.pgtfs if pgtf.exponent < diff]:
                    shells.extend(explode(gtf))
                else:
                    shells.append(gtf)

            elif split:
                tail = [pgtf for pgtf in gtf.pgtfs if pgtf.exponent < split]
                if tail:
                    for pgtf in tail:
                        gtf.pgtfs.remove(pgtf)
                    shells.append(gtf)
                    shells.extend(explode(GTF(gtf.shell_type, tail, gtf.scale, gtf.ecp)))
                else:
                    shells.append(gtf)

            elif skip and number in skip:
                shells.append(gtf)

            else:
                shells.extend(explode(gtf))

        self.gtfs = shells

        return self

    def crystal_input(self, electrons=None):
        """
        CRYSTAL input for the basis set: the shells with the electron
        occupation numbers distributed over the pools (see get_electrons)
        """
        output = ''
        self.electrons = 0

        pools = list(electrons or [])
        if len(pools) < 6:
            pools += [0] * (6 - len(pools))

        for gtf in self.gtfs:
            nelec = occupy_shell(gtf.shell_type, pools)
            self.electrons += nelec
            output += gtf.crystal_input(nelec) + '\n'

        return output.rstrip()

    def gaussian_input(self):
        output = ''

        for gtf in self.gtfs:
            output += gtf.gaussian_input() + '\n'

        output += '****\n'

        return output


class BasisSet(object):
    """
    Basis set of a single atom, possibly with an ECP
    """

    def __init__(self, atomic_number, basis=None, ecp=None, electrons=None, nat=None, ecp_hack=None):
        """
        atomic_number - atomic number of the element
        basis - Basis instance
        ecp - ECP instance
        electrons - distribution of electrons per shell type (see get_electrons)
        nat - atomic number as to be given in CRYSTAL input, 200 + atomic_number
              by default when an ECP is attached
        ecp_hack - ECP keyword (e.g. HAYWSC) to print instead of the ECP data
        """
        self.descr = chemical_symbols[atomic_number]
        self.atomic_number = atomic_number
        self.basis = basis
        self.ecp = ecp
        self.electrons = electrons or []

        if nat is None:
            nat = 200 + atomic_number if ecp or ecp_hack else atomic_number
        self.nat = nat
        self.ecp_hack = ecp_hack

        if not self.electrons:
            core = 0
            if self.ecp:
                assert self.ecp.core == self.atomic_number - self.ecp.z_eff, \
                    'BUG: ECP charge is inconsistent!'
                core = self.ecp.core
            self.electrons = get_electrons(atomic_number, core)

    def __repr__(self):
        output = [self.descr.lower().capitalize(), self.atomic_number]

        if self.basis:
            output.append(self.basis)
        if self.ecp:
            output.append(self.ecp)

        return pformat(output)

    def crystal_input(self, electrons=None):
        """
        CRYSTAL basis set input for the atom, including the ECP, if present
        """
        if electrons:
            self.electrons = electrons

        output = ['%d %d' % (self.nat, len(self.basis.gtfs))]

        if self.ecp:
            output.append(self.ecp.crystal_input())
        elif self.ecp_hack:
            output.append(self.ecp_hack)

        output.append(self.basis.crystal_input(copy.copy(self.electrons)))

        return '\n'.join(output) + '\n'

    def gaussian_input(self):
        output = '%s%5d\n' % (self.descr, 0)
        output += str(self.basis.gaussian_input())
        output += '\n'

        if self.ecp:
            output += '%s%5d\n' % (self.descr, 0)
            output += str(self.ecp.gaussian_input())
        output += '\n'

        return output


def parse_bs(text):
    """
    Parse a basis set input in Gaussian94 format, such as served by the
    Basis Set Exchange (https://www.basissetexchange.org), into a tuple
    of BasisSet objects, one per element found. The ECPs, if any, are
    matched to the elements by their chemical symbols.
    """
    numbers = dict((symbol.upper(), number) for symbol, number in atomic_numbers.items())

    parsed = grammar.parse_string(text)
    basis_specs = parsed[0]
    ecp_specs = parsed[1] if len(parsed) > 1 else []

    ecps = {}
    for spec in ecp_specs:
        assert spec.element not in ecps, \
            'More than one ECP for %s' % spec.element
        ecps[spec.element] = spec

    atoms = []

    for spec in basis_specs:
        element = spec.element
        assert element in numbers, 'Unknown element symbol: %s' % element

        logger.debug('parsing basis set for %s', element)

        gtfs = []
        for block in spec.shells:
            label, nprimitives, scale = block[0]
            assert label in shell_types, \
                '%s shells are not supported by CRYSTAL' % label

            primitives = block[1:]
            assert nprimitives == len(primitives), \
                'Wrong number of primitives in the %s shell' % label

            pgtfs = [PGTF(primitive[0], list(primitive[1:])) for primitive in primitives]
            gtfs.append(GTF(shell_types[label], pgtfs, scale))

        basis = Basis(gtfs)
        ecp = None

        if element in ecps:
            spec = ecps.pop(element)
            components = spec.components

            assert spec.lmax + 1 == len(components), \
                'Wrong number of components in ECP'
            assert spec.lmax <= 5, \
                'CRYSTAL supports ECP components up to H potential'

            logger.debug('parsing ECP for %s: lmax %d, core %d electrons',
                         element, spec.lmax, spec.core)

            # the component with the maximum angular momentum comes first,
            # then the components with l = 0, 1, ..., lmax - 1
            angular_momenta = [spec.lmax] + list(range(spec.lmax))

            ecp_gtfs = []
            for angular_momentum, component in zip(angular_momenta, components):
                nterms, terms = component[0], component[1:]
                assert nterms == len(terms), \
                    'Wrong number of gaussian terms in ECP'

                pgtfs = [PGTF(term[1], term[2], term[0]) for term in terms]
                ecp_gtfs.append(GTF(angular_momentum, pgtfs, ecp=True))

            ecp = ECP(spec.lmax, spec.core, numbers[element] - spec.core, ecp_gtfs)

        atoms.append(BasisSet(numbers[element], basis, ecp))

    assert not ecps, \
        'ECPs for %s have no matching basis sets' % ', '.join(ecps)

    return tuple(atoms)


def download_bse(name, elements, version=None, role=None):
    """
    Download a basis set from the Basis Set Exchange library
    (https://www.basissetexchange.org) in Gaussian94 format and parse it
    into a tuple of BasisSet objects, ready for CRYSTAL input generation
    via BasisSet.crystal_input().

    name - basis set name as used by the Basis Set Exchange, e.g. 'def2-TZVP'
    elements - chemical symbol(s) or atomic number(s): a single item or an iterable
    version - version of the basis set, the most recent one by default
    role - role of the basis set, 'orbital' by default
    """
    if isinstance(elements, (str, int)):
        elements = [elements]

    numbers = []
    for element in elements:
        if isinstance(element, str):
            assert element.title() in atomic_numbers, \
                'Unknown chemical symbol: %s' % element
            numbers.append(atomic_numbers[element.title()])
        else:
            numbers.append(int(element))

    params = {'elements': ','.join(str(number) for number in numbers)}
    if version is not None:
        params['version'] = version
    if role is not None:
        params['role'] = role

    url = '%s/api/basis/%s/format/gaussian94/' % (BSE_URL, quote(name))
    response = requests.get(url, params=params)

    if not response.ok:
        try:
            message = response.json().get('message', '')
        except ValueError:
            message = ''
        raise RuntimeError('Unable to download %s from the Basis Set Exchange: %s'
                           % (name, message or response.reason))

    return parse_bs(response.text)
