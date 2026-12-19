"""
SQL CHECK expression helpers shared by the models (and copied, frozen, into
migrations). SQLite stores text in INTEGER columns if asked, and "abc" passes
"n >= 0" because text sorts after numbers, so numeric checks include
typeof(...) = 'integer'. Dates are checked for being real calendar days:
SQLite's date() turns 2026-02-30 into 2026-03-02, so date(x) IS x only holds
for real dates.
"""


def is_int(column: str) -> str:
    return f"typeof({column}) = 'integer'"


def nullable_int(column: str, condition: str) -> str:
    return f"{column} IS NULL OR ({is_int(column)} AND {condition})"


def real_date(column: str) -> str:
    return (f"{column} GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]' "
            f"AND date({column}) IS {column}")


def lower_hex(column: str, length: int) -> str:
    return f"length({column}) = {length} AND {column} NOT GLOB '*[^0-9a-f]*'"
