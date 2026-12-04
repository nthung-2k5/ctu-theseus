"""What kind of column a table feature is, and whether a text column has too many distinct values to learn from.

The snapshot decides a column's kind from its cells (`services/snapshot.scalar_column_type`) and the dataset health
report decides it from counts the database computes; both go through `is_number_column`, so the report describes the
column the snapshot will build.

A text column is one-hot encoded inside the model (one feature per distinct value). That is fine for "job" or
"month", and poor for a column where most values are rare: an identifier or free text gives each row a value seen
nowhere else, so the model learns nothing from it (or memorises it), and hundreds of categories make the model wide and
slow while each one is backed by a handful of rows. `cardinality_issue` flags both, so the user hears it before
training rather than reading it off a disappointing score.
"""

from typing import Literal

CardinalityIssue = Literal["identifier", "many_values"]

# A text column with more distinct values than this is flagged: past a few dozen categories, most are rare.
MANY_VALUES = 50
# ... and one where at least this share of the filled cells are distinct is an identifier or free text, provided it has
# enough filled cells for the share to mean something.
IDENTIFIER_SHARE = 0.9
IDENTIFIER_MIN_FILLED = 20


def is_number_column(filled: int, numbers: int) -> bool:
    """A column is a number column when at least half of its filled (non-empty) cells are numbers; an empty column
    counts as numbers."""
    return filled == 0 or numbers * 2 >= filled


def cardinality_issue(distinct: int, filled: int) -> CardinalityIssue | None:
    """For a text column: "identifier" when almost every filled cell is different, "many_values" when it has more than
    `MANY_VALUES` distinct values, else None."""
    if filled >= IDENTIFIER_MIN_FILLED and distinct >= IDENTIFIER_SHARE * filled:
        return "identifier"
    if distinct > MANY_VALUES:
        return "many_values"
    return None
