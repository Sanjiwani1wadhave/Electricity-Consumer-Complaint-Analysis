"""measures.py: the single place where every measure is calculated.

Every other file (dashboard, report, statement) imports from here.
Each measure is defined once, as agreed with the client (BRD R10).
"""
from datetime import datetime, time, timedelta
import polars as pl


def _hours_to_close(dockets):
    """Waiting time of each docket in hours: closed time minus logged time.

    A docket that is still open has no closed time, so it gives no value.
    """
    return (dockets["closed_at"] - dockets["logged_at"]).dt.total_seconds() / 3600


def volume(dockets):
    """How many dockets were logged, closed and open, by day, nature and subdivision (R11)."""
    return (
        dockets.with_columns(pl.col("logged_at").dt.date().alias("day"))
        .group_by("day", "nature", "subdivision")
        .agg(
            logged=pl.len(),
            closed=pl.col("closed_at").is_not_null().sum(),
        )
        .with_columns(open=pl.col("logged") - pl.col("closed"))
        .sort("day", "nature", "subdivision")
    )


def median_time_to_close(dockets):
    """Middle time to restore supply, in hours: half were restored faster, half slower (R12)."""
    return _hours_to_close(dockets).median()


def p90_time_to_close(dockets):
    """Time in hours within which 9 out of 10 dockets were restored (R12).

    Method (nearest rank): sort the waiting times from shortest to longest and
    take the first one that has at least 90 percent of all waiting times at or
    below it.
    """
    hours = _hours_to_close(dockets).drop_nulls().sort()
    n = len(hours)
    if n == 0:
        return None
    rank = (9 * n + 9) // 10  # 90 percent of n, rounded up
    return hours[rank - 1]


def open_backlog(dockets, as_of_date):
    """Dockets still open at the end of a day, and how old they are (R14).

    A docket is open at the end of a day if it was logged before that day ended
    and has no closed time, or was closed after that day ended. Its age is the
    hours from logging to the end of that day (midnight).
    """
    end_of_day = datetime.combine(as_of_date, time.min) + timedelta(days=1)
    still_open = (pl.col("logged_at") < end_of_day) & (
        pl.col("closed_at").is_null() | (pl.col("closed_at") >= end_of_day)
    )
    return (
        dockets.filter(still_open)
        .with_columns(
            ((pl.lit(end_of_day) - pl.col("logged_at")).dt.total_seconds() / 3600).alias(
                "age_hours"
            )
        )
        .select("docket_no", "age_hours")
        .sort("docket_no")
    )

def batch_closed():
    """Flag for dockets closed exactly at 08:00, 16:00 or 00:00.

    Clerks close dockets in batches at those times, so the closed time is not a
    reliable restoration time. Use it as an expression, for example
    dockets.filter(~batch_closed()). A docket with no closed time is not flagged.
    """
    closed = pl.col("closed_at")
    return (
        closed.is_not_null()
        & (closed.dt.minute() == 0)
        & (closed.dt.second() == 0)
        & closed.dt.hour().is_in([0, 8, 16])
    )


def share_within_standard(dockets, targets, exclude_batch_closed=False):
    """Share of dockets restored within the time allowed, urban and rural separately (R13, R18).

    dockets needs: nature, area_type ("urban" or "rural"), logged_at, closed_at.
    targets needs: NATURE, URBAN_HRS, RURAL_HRS, as in the client's targets file.
    A docket is within the standard when its waiting time is less than or equal
    to the hours allowed. Open dockets are left out because they have no waiting
    time yet, and so are dockets whose nature has no target.
    With exclude_batch_closed=True, dockets closed exactly at 08:00, 16:00 or
    00:00 are also left out. Call the function both ways to report both shares.
    """
    allowed = targets.select(
        pl.col("NATURE").alias("nature"),
        pl.col("URBAN_HRS").cast(pl.Float64),
        pl.col("RURAL_HRS").cast(pl.Float64),
    )
    closed = dockets.filter(
        pl.col("closed_at").is_not_null() & pl.col("area_type").is_not_null()
    )
    if exclude_batch_closed:
        closed = closed.filter(~batch_closed())
    closed = closed.join(allowed, on="nature", how="inner")
    closed = closed.with_columns(
        _hours_to_close(closed).alias("hours"),
        allowed_hours=pl.when(pl.col("area_type") == "urban")
        .then(pl.col("URBAN_HRS"))
        .otherwise(pl.col("RURAL_HRS")),
    )
    return (
        closed.group_by("area_type")
        .agg(
            closed=pl.len(),
            within=(pl.col("hours") <= pl.col("allowed_hours")).sum(),
        )
        .with_columns(share=pl.col("within") / pl.col("closed"))
        .sort("area_type")
    )

RURAL_SUBDIVISIONS = ["HINGNA", "KAMPTEE", "BUTIBORI"]


def add_area_type(dockets):
    """Add area_type and area_reason columns to each docket (R19).

    Rural if the consumer category (cons_cat) is AG, or the subdivision is
    Hingna, Kamptee or Butibori. A docket that is not rural by these rules and
    has no subdivision or no consumer category is set aside: area_type is empty
    and area_reason says why (client instruction, 17 Dec). All others are urban.
    Expects subdivision names already cleaned to one official spelling in capitals.
    """
    is_rural = (pl.col("cons_cat") == "AG") | pl.col("subdivision").is_in(
        RURAL_SUBDIVISIONS
    )
    no_subdivision = pl.col("subdivision").is_null()
    blank_category = pl.col("cons_cat").is_null()
    return dockets.with_columns(
        pl.when(is_rural)
        .then(pl.lit("rural"))
        .when(no_subdivision | blank_category)
        .then(pl.lit(None, dtype=pl.String))
        .otherwise(pl.lit("urban"))
        .alias("area_type"),
        pl.when(is_rural)
        .then(pl.lit(None, dtype=pl.String))
        .when(no_subdivision)
        .then(pl.lit("AREA_NO_SUBDIVISION"))
        .when(blank_category)
        .then(pl.lit("AREA_BLANK_CATEGORY"))
        .alias("area_reason"),
    )


def count_set_aside(dockets):
    """Number of set-aside dockets for each reason code.

    dockets needs the area_reason column added by add_area_type.
    """
    return (
        dockets.filter(pl.col("area_reason").is_not_null())
        .group_by("area_reason")
        .len(name="dockets")
        .sort("area_reason")
    )

def add_storm_flag(dockets, storm_days):
    """Add a storm_day column: True when a docket was logged on a storm date
    in a storm subdivision, for the whole calendar day (client rule, 17 Dec).

    storm_days needs: STORM_DATE (a date) and SUBDIVISION, one row per storm
    day and subdivision.
    """
    storms = (
        storm_days.select(
            pl.col("STORM_DATE").alias("_log_date"),
            pl.col("SUBDIVISION").alias("subdivision"),
        )
        .unique()
        .with_columns(pl.lit(True).alias("storm_day"))
    )
    return (
        dockets.with_columns(pl.col("logged_at").dt.date().alias("_log_date"))
        .join(storms, on=["_log_date", "subdivision"], how="left")
        .with_columns(pl.col("storm_day").fill_null(False))
        .drop("_log_date")
    )
