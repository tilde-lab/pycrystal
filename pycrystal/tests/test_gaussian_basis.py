
import os

import pytest
import requests

from pycrystal import parse_bs, download_bse
from pycrystal.gaussian_basis import get_electrons, occupy_shell
from pycrystal.tests import TEST_DIR

DATA_DIR = os.path.join(TEST_DIR, 'data')


def read_fixture(filename):
    with open(os.path.join(DATA_DIR, filename)) as f:
        return f.read()


def test_get_electrons():
    """Electron configurations for all-electron atoms"""
    assert get_electrons(8) == [4, 0, 4, 0, 0]        # O: 1s2 2s2 2p4
    assert get_electrons(26) == [8, 0, 12, 6, 0]      # Fe: ... 4s2 3d6
    assert sum(get_electrons(92)) == 92               # U: total must equal Z


def test_get_electrons_ecp():
    """Electron configurations with core electrons removed"""
    # Zn with 10 core electrons, as in CRYSTAL test39
    assert get_electrons(30, 10) == [4, 0, 6, 10, 0]
    # Mo with LANL2DZ ECP: 28 core electrons replaced
    assert get_electrons(42, 28) == [3, 0, 6, 5, 0]
    # Na with LANL2DZ ECP: 10 core electrons replaced
    assert get_electrons(11, 10) == [1, 0, 0, 0, 0]


def test_occupy_shell():
    """Electron occupations of shells, sp shells collect s- and p-electrons"""
    # the order of Zn shells as in CRYSTAL test39: sp sp sp d d d
    pools = list(get_electrons(30, 10))
    assert [occupy_shell(shell_type, pools) for shell_type in (1, 1, 1, 3, 3, 3)] == [8, 2, 0, 10, 0, 0]

    # explicit occupations, one pool per shell type
    pools = [0, 8, 0, 0, 0, 0]
    assert occupy_shell(1, pools) == 8


def test_parse_all_electron():
    """All-electron basis set from the Basis Set Exchange"""
    oxygen, = parse_bs(read_fixture('bse_def2tzvp_O_Mo.g94').split('****')[0] + '****\n')
    assert oxygen.descr == 'O'
    assert oxygen.atomic_number == 8
    assert len(oxygen.basis.gtfs) == 11
    assert oxygen.ecp is None
    # shells: s s s s s p p p d d f
    assert [gtf.shell_type for gtf in oxygen.basis.gtfs] == [0, 0, 0, 0, 0, 2, 2, 2, 3, 3, 4]


def test_parse_ecp():
    """Basis set with an ECP from the Basis Set Exchange"""
    _, molybdenum = parse_bs(read_fixture('bse_def2tzvp_O_Mo.g94'))
    assert molybdenum.ecp is not None
    assert molybdenum.ecp.z_eff == 42 - 28
    assert molybdenum.ecp.core == 28
    assert molybdenum.ecp.lmax == 3
    assert molybdenum.nat == 242

    # the ECP input matches the reference of the Basis Set Exchange
    reference = ['INPUT', '14 2 4 4 4 0 0',
                 '9.4500000000 -24.8051770700 0', '4.7200000000 -4.1537815500 0',
                 '9.7145938000 180.1031085000 0', '4.6805004000 24.9972279100 0',
                 '9.4500000000 24.8051770700 0', '4.7200000000 4.1537815500 0',
                 '8.1421366000 123.7727523100 0', '4.6259863000 19.5302280000 0',
                 '9.4500000000 24.8051770700 0', '4.7200000000 4.1537815500 0',
                 '6.6184148000 48.3750222900 0', '3.2487516000 8.8920527400 0',
                 '9.4500000000 24.8051770700 0', '4.7200000000 4.1537815500 0']
    produced = [line.split() for line in molybdenum.ecp.crystal_input().splitlines()]
    assert produced[0] == [reference[0]]
    assert [int(n) for n in produced[1]] == [int(n) for n in reference[1].split()]
    for got, expected in zip(produced[2:], reference[2:]):
        for got_number, expected_number in zip(got, expected.split()):
            assert abs(float(got_number) - float(expected_number)) < 1e-8


def test_parse_ecp_r_powers():
    """ECP terms with r powers 0, 1 and 2, as written by the Basis Set Exchange"""
    # reference: the Crystal format output of the Basis Set Exchange
    molybdenum, = parse_bs(read_fixture('bse_lanl2dz_Mo.g94'))
    assert molybdenum.ecp.crystal_input().splitlines()[:3] == \
        ['INPUT', '14 5 3 4 5 0 0', '    537.966780700000     -0.046949200000        -2']

    # Na has Zeff of 1 with 10 core electrons replaced
    natrium, = parse_bs(read_fixture('bse_lanl2dz_Na.g94'))
    assert natrium.ecp.z_eff == 1
    assert natrium.nat == 211


def test_parse_ecp_matching():
    """ECPs are matched to the elements by their chemical symbols"""
    hydrogen, molybdenum = parse_bs(read_fixture('bse_def2svp_H_Mo.g94'))
    assert hydrogen.ecp is None           # H must not get the ECP of Mo
    assert hydrogen.nat == 1
    assert molybdenum.ecp is not None
    assert molybdenum.ecp.core == 28


def test_parse_sp_shells():
    """Pople basis set with sp shells"""
    carbon, = parse_bs(read_fixture('bse_631g_C.g94'))
    assert [gtf.shell_type for gtf in carbon.basis.gtfs] == [0, 1, 1]
    # the sp shells hold two contraction coefficients
    assert all(len(gtf.pgtfs[0].coefficients) == 2 for gtf in carbon.basis.gtfs[1:])

    # CRYSTAL input: the sp shell collects 2 s-electrons and 2 p-electrons
    expected = """6 3
0 0 6 2.0 1.00
   3047.524900000000      0.001834700000
    457.369510000000      0.014037300000
    103.948690000000      0.068842600000
     29.210155000000      0.232184400000
      9.286663000000      0.467941300000
      3.163927000000      0.362312000000
0 1 3 4.0 1.00
      7.868272400000     -0.119332400000      0.068999100000
      1.881288500000     -0.160854200000      0.316424000000
      0.544249300000      1.143456400000      0.744308300000
0 1 1 0.0 1.00
      0.168714400000      1.000000000000      1.000000000000"""
    assert carbon.crystal_input().rstrip() == expected


def test_gaussian_input_roundtrip():
    """The Gaussian94 input restores the same basis set"""
    oxygen, molybdenum = parse_bs(read_fixture('bse_def2tzvp_O_Mo.g94'))
    text = oxygen.gaussian_input() + molybdenum.gaussian_input() + molybdenum.ecp.gaussian_input()
    oxygen2, molybdenum2 = parse_bs(text)
    assert oxygen2.crystal_input() == oxygen.crystal_input()
    assert molybdenum2.crystal_input() == molybdenum.crystal_input()


def parse_oxygen():
    """The def2-TZVP oxygen basis set of all the tests of the optimization marking"""
    text = read_fixture('bse_def2tzvp_O_Mo.g94').split('****')[0] + '****\n'
    oxygen, = parse_bs(text)
    return oxygen


def test_mark4opt_emission():
    """Marked exponents are emitted as the @<exponent:step> directives"""
    oxygen = parse_oxygen()
    oxygen.basis.mark4opt(cutoff=0.5, limit=0.01)

    output = oxygen.crystal_input()
    assert output.count('@<') == 3  # the exponents below the cutoff of 0.5
    assert '@<0.4647474099:0.01000>      1.000000000000' in output
    assert '@<0.1850453636:0.01000>      1.000000000000' in output
    assert '@<0.1747842127:0.01000>      0.244460696630' in output
    # the exponents above the cutoff are emitted plainly
    assert '      0.529351179430' in output
    assert '@<0.5293511794' not in output


def test_mark4opt_values():
    """Marking by values emits @<exponent> without a step, sp coefficients follow"""
    carbon, = parse_bs(read_fixture('bse_631g_C.g94'))
    carbon.basis.mark4opt(values=[0.1687144])

    output = carbon.crystal_input()
    assert output.count('@<') == 1
    assert '     @<0.1687144000>      1.000000000000      1.000000000000' in output
    assert '@<0.1687144000:' not in output  # no step limit was given


def test_unmark_and_undo():
    """Unmarking clears the directives, undo reverts one operation at a time"""
    oxygen = parse_oxygen()
    plain = oxygen.crystal_input()

    oxygen.basis.mark4opt(cutoff=0.5, limit=0.01)
    assert '@<' in oxygen.crystal_input()

    oxygen.basis.undo()
    assert oxygen.crystal_input() == plain  # the marking is reverted

    oxygen.basis.mark4opt(cutoff=0.5, limit=0.01)
    oxygen.basis.unmark()
    assert '@<' not in oxygen.crystal_input()

    oxygen.basis.undo()
    assert '@<' in oxygen.crystal_input()  # the unmarking is reverted


def test_sticky_step_limit():
    """The step limit persists across unmarking and re-marking without one"""
    oxygen = parse_oxygen()
    oxygen.basis.mark4opt(cutoff=0.5, limit=0.01)
    oxygen.basis.unmark()
    oxygen.basis.mark4opt(cutoff=0.5)  # no step limit this time

    output = oxygen.crystal_input()
    assert output.count('@<') == 3
    assert '@<0.4647474099:0.01000>' in output  # the step is still there


def test_add4opt_marking_pipeline():
    """New diffuse shells carry the step limit seeded by add4opt when marked"""
    oxygen = parse_oxygen()
    oxygen.basis.decontract()
    oxygen.basis.add4opt(down=True, n=1, lim=0.001)
    oxygen.basis.mark4opt(cutoff=1.0)

    output = oxygen.crystal_input()
    assert '@<0.3225000000:0.00100>' in output  # the new d shell
    assert '@<0.7140000000:0.00100>' in output  # the new f shell
    assert '@<0.6450000000>' in output  # an original shell marked without a step
    assert output.count('@<') == 7


def test_marks_do_not_leak_into_gaussian_input():
    """The Gaussian94 output is unaffected by the marks and round trips"""
    oxygen = parse_oxygen()
    oxygen.basis.mark4opt(cutoff=1.0, limit=0.01)

    gaussian = oxygen.gaussian_input()
    assert '@<' not in gaussian

    oxygen2, = parse_bs(gaussian)
    assert '@<' not in oxygen2.crystal_input()


def test_download_bse():
    """Live download from the Basis Set Exchange"""
    pytest.importorskip('requests')
    try:
        oxygen, = download_bse('def2-TZVP', 'O')
    except (requests.exceptions.RequestException, RuntimeError):
        pytest.skip('Basis Set Exchange is not available')
    assert oxygen.descr == 'O'
    assert len(oxygen.basis.gtfs) == 11

    try:
        molybdenum, = download_bse('def2-TZVP', 42, version=1, role='orbital')
    except (requests.exceptions.RequestException, RuntimeError):
        pytest.skip('Basis Set Exchange is not available')
    assert molybdenum.ecp is not None
    assert molybdenum.crystal_input().startswith('242 14')
