import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from executor import ProgramError, execute_program, parse_number

# Programs below are real gold programs from FinQA dev (checked 2026-12-15).
TABLE = [["december 31,", "2016", "2015", "2014"],
         ["balance at january 1", "$ 373", "$ 394", "$ 392"],
         ["settlements", "-10", "-12", "-12"],
         ["currency translation adjustments", "$ -6129 ( 6129 )",
          "$ -3929 ( 3929 )", "$ -2207 ( 2207 )"]]


def test_simple_divide_const():
    assert execute_program("divide(637, const_5)").answer == pytest.approx(127.4)

def test_ref_chain_percentage():
    r = execute_program("subtract(193.5, const_100), divide(#0, const_100)")
    assert r.answer == pytest.approx(0.935)
    assert len(r.trace()) == 2

def test_percent_and_exp():
    # FinQA executes % as a fraction (6.9% = 0.069), verified vs gold
    # exe_ans: divide(6.9%, const_100), add(const_1, #0), exp(#1, 10),
    # multiply(4273.1, #2) -> 4302.67611 in dev.
    r = execute_program("divide(6.9%, const_100), add(const_1, #0), exp(#1, 10), multiply(4273.1, #2)")
    assert r.answer == pytest.approx(4302.67611, rel=1e-4)
    assert execute_program("multiply(526.5, 2.4%)").answer == pytest.approx(12.636)

def test_greater_yes_no():
    assert execute_program("greater(284, 197)").answer == "yes"
    assert execute_program("greater(14, 19)").answer == "no"
    assert execute_program(
        "subtract(17.84, 4.11), subtract(60.15, 41.30), greater(#0, #1)"
    ).answer == "no"

def test_table_average():
    assert execute_program("table_average(settlements, none)", TABLE).answer \
        == pytest.approx(-34 / 3)

def test_table_ops_and_accounting_negatives():
    assert execute_program("table_max(balance at january 1, none)", TABLE).answer == 394
    assert execute_program("table_min(balance at january 1, none)", TABLE).answer == 373
    assert execute_program("table_sum(balance at january 1, none)", TABLE).answer == 1159
    # $-6129 (6129) style cells parse as negative
    assert execute_program(
        "table_average(currency translation adjustments, none)", TABLE
    ).answer == pytest.approx((-6129 - 3929 - 2207) / 3)

def test_parse_number():
    assert parse_number("$ 2457") == 2457
    assert parse_number("( 0.3 )") == -0.3
    assert parse_number("1,234.5") == 1234.5
    assert parse_number("const_m1") == -1
    assert parse_number("none") is None
    assert parse_number("revenue") is None

@pytest.mark.parametrize("bad", [
    "", "divide(1, 0)", "add(1)", "unknown_op(1, 2)", "add(#0, 1)",
    "__import__('os')", "add(1, 2); divide(3, 1)", "eval(1, 2)",
    "table_sum(revenue, none)",          # no table provided
    "divide(abc, 2)", "add(1, 2", "exp(2, 1000)",
])
def test_invalid_programs_raise(bad):
    with pytest.raises(ProgramError):
        execute_program(bad)

def test_table_row_not_found():
    with pytest.raises(ProgramError):
        execute_program("table_sum(nonexistent row xyz, none)", TABLE)
