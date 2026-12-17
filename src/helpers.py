"""Small helper functions shared by the EDA and modeling notebooks."""

import numpy as np
import pandas as pd


def gain_lift_at_fraction(y_true, positive_probability, fraction=0.20):
    # gain and lift for the top 20% of scores
    # gain = share of all refunds found in the top fraction, lift = gain divided by the fraction checked
    # we shuffle first so complaints with the same score end up in random order (matters for the baseline)
    results = pd.DataFrame({"actual": np.asarray(y_true, dtype=int), "probability": positive_probability}).sample(frac=1, random_state=0)
    results = results.sort_values("probability", ascending=False, kind="stable")
    number_contacted = max(1, int(np.ceil(fraction * len(results))))
    contacted = results.iloc[:number_contacted]
    actual_fraction_contacted = number_contacted / len(results)
    gain = contacted["actual"].sum() / results["actual"].sum()
    lift = gain / actual_fraction_contacted
    return gain, lift


def cumulative_gain_curve(y_true, positive_probability, steps=50):
    # cumulative gain at many fractions so we can draw the gain chart without extra libraries
    fractions = np.linspace(0.02, 1.0, steps)
    gains = [gain_lift_at_fraction(y_true, positive_probability, f)[0] for f in fractions]
    return pd.DataFrame({"fraction_checked": fractions, "gain": gains})


def refund_rate_table(data, column, target="refund", min_count=0):
    # groupby summary used all through the EDA: how many complaints and what share got money back
    table = data.groupby(column)[target].agg(complaints="size", refund_rate="mean")
    table = table[table["complaints"] >= min_count]
    return table.sort_values("refund_rate", ascending=False)
