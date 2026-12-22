"""The two rubrics plumb scores against.

ML Test Score: Breck, Cai, Nielsen, Salib, Sculley, "The ML Test Score: A Rubric
for ML Production Readiness and Technical Debt Reduction", IEEE Big Data 2017.
The numbering (Tables I-IV) and scoring (section V.A, Table V) are the paper's; the test
titles and band texts are our own short labels.

Rules of ML: Martin Zinkevich, "Rules of Machine Learning: Best Practices for ML
Engineering", https://developers.google.com/machine-learning/guides/rules-of-ml

Both were checked against their sources on 2026-12-20.
"""

from __future__ import annotations

# Section V.A: half a point for a test someone ran by hand and wrote up, a full point for one
# that a system runs again and again.
POINTS = {"none": 0.0, "manual": 0.5, "automated": 1.0}

SECTIONS = {
    "data": "Data and features",
    "model": "Building the model",
    "infra": "Pipeline and release",
    "monitor": "Watching it live",
}

MLTS = {
    "data": [
        "Write down what valid feature values look like",
        "Show that each feature helps",
        "Weigh each feature's cost against its value",
        "Enforce rules on which data may be used",
        "Protect private data throughout the pipeline",
        "Make it quick to try a new feature",
        "Test the code that builds features",
    ],
    "model": [
        "Review and version the model's code and settings",
        "Check that offline gains show up in live results",
        "Tune the hyperparameters",
        "Know what an old model costs you",
        "Compare against a simpler model",
        "Check quality on each group that matters",
        "Check that the model treats people fairly",
    ],
    "infra": [
        "Get the same model when training again",
        "Unit-test the model code",
        "Test the whole pipeline together",
        "Check quality before release",
        "Be able to trace one prediction step by step",
        "Try a new model on a little traffic first",
        "Be able to go back to an earlier model",
    ],
    "monitor": [
        "Hear about it when something upstream changes",
        "Check live inputs against the expected values",
        "Compare features in training and in use",
        "Notice when the live model gets old",
        "Catch missing and infinite numbers",
        "Watch speed, memory and throughput",
        "Watch prediction quality on live data",
    ],
}

# Table V. Upper bounds are inclusive: (0,1] means 0 < s <= 1.
BANDS = [
    (0.0, "Still research, not ready for production."),
    (1.0, "Some testing, but expect serious gaps."),
    (2.0, "The production basics are started and need more work."),
    (3.0, "Fairly well tested, with more left to automate."),
    (5.0, "Well tested and monitored, enough for systems that matter most."),
    (float("inf"), "Outstanding testing and monitoring."),
]

# Only the rules plumb has an audit for. Full list: 43 rules on the page above.
RULES = {
    1: "Don't be afraid to launch a product without machine learning.",
    2: "First, design and implement metrics.",
    5: "Test the infrastructure independently from the machine learning.",
    8: "Know the freshness requirements of your system.",
    9: "Detect problems before exporting models.",
    10: "Watch for silent failures.",
    11: "Give feature columns owners and documentation.",
    14: "Starting with an interpretable model makes debugging easier.",
    22: "Clean up features you are no longer using.",
    24: "Measure the delta between models.",
    29: "The best way to make sure that you train like you serve is to save the set of "
        "features used at serving time, and then pipe those features to a log to use "
        "them at training time.",
    32: "Re-use code between your training pipeline and your serving pipeline whenever "
        "possible.",
    33: "If you produce a model based on the data until January 5th, test the model on "
        "the data from January 6th and after.",
    37: "Measure Training/Serving Skew.",
}


def mlts_id(section: str, n: int) -> str:
    return f"mlts-{section}-{n}"


def mlts_title(section: str, n: int) -> str:
    return MLTS[section][n - 1]


def band(score: float) -> str:
    for upper, text in BANDS:
        if score <= upper:
            return text
    return BANDS[-1][1]


def band_label(score: float) -> str:
    """Table V's range for a score, as the paper writes it."""
    if score == 0:
        return "0"
    for lo, hi in [(0, 1), (1, 2), (2, 3), (3, 5)]:
        if lo < score <= hi:
            return f"({lo},{hi}]"
    return ">5"
