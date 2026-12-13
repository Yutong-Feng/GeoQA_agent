"""Runs the repository's difference in differences on the arrivals panel for the 2024 visa exemption."""

import sys
from pathlib import Path
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from arrivals import arrivals_panel  # noqa: E402

from geoqa.experiment.agent import ExperimentRunner  # noqa: E402
from tests.fakes import FakeDataAgent, _schema  # noqa: E402

PANEL = arrivals_panel()
DATA = FakeDataAgent({"visitor_arrivals": (
    _schema("visitor_arrivals", "Monthly international visitor arrivals to Singapore by market of residence, "
            "one row per market and month (SingStat)", PANEL, {"arrivals": "visitors/month"}, time_field="month"),
    PANEL, "international_visitor_arrivals_by_residence_monthly.csv")})
RUNNER = ExperimentRunner(DATA)


def did_spec(pre: tuple[str, str], post: tuple[str, str]) -> dict:
    """The visa exemption as a DiD spec: China treated from `post` on, every other market a control."""
    return {"method": "did", "dataset": "visitor_arrivals", "outcome": "log_arrivals", "unit_field": "market",
            "time_field": "month", "treated": [{"field": "market", "op": "==", "value": "China"}],
            "pre": {"start": pre[0], "end": pre[1]}, "post": {"start": post[0], "end": post[1]}}


if __name__ == "__main__":
    for name, pre, post in [
        ("recovery year as baseline", ("2023-03-01", "2024-02-01"), ("2024-03-01", "2025-03-01")),
        ("pre-COVID baseline", ("2018-03-01", "2019-02-01"), ("2024-03-01", "2025-03-01")),
    ]:
        r = RUNNER.run(did_spec(pre, post))
        att = next(e for e in r.estimates if e.name == "att")
        print(f"{name}: ATT={att.value:.3f} (x{__import__('math').exp(att.value):.2f}) CI={att.ci} p={att.p_value:.2g}",
              {k: round(v, 4) for k, v in r.diagnostics.items()})
