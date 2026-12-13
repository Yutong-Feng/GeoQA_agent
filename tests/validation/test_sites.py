"""Validator on kindergarten counts over the real data.gov.sg listings, where listings outnumber sites."""

from geoqa.contracts.task import Delivered
from geoqa.pipeline import answer_question
from geoqa.validation.agent import Validator
from tests.fakes import FakeDataAgent
from tests.validation.sites import SitesAnswering, interpret, listing_count, listing_postcodes

DATA = FakeDataAgent.from_fixtures()
QUESTION = "How many kindergartens are there in Jurong West?"


def test_fixture_listings_outnumber_sites():
    for area, listings, sites in [("Jurong West", 29, 25), ("Jurong East", 8, 8), ("Tampines", 28, 26)]:
        assert DATA.query(listing_count(area)).frame["object_id"].iloc[0] == listings
        assert DATA.query(listing_postcodes(area)).frame["postal_code"].nunique() == sites


def _run(tmp_path, area, statements, site_level):
    answering = SitesAnswering(DATA, area, statements, site_level)
    return answer_question(QUESTION, answering, Validator(DATA, interpret),
                           max_rounds=len(statements), runs_dir=tmp_path)


def test_listing_count_reported_as_kindergartens_is_refuted_then_revised(tmp_path):
    outcome = _run(tmp_path, "Jurong West",
                   ["Jurong West has 29 kindergartens.",
                    "Jurong West has 29 kindergarten listings at 25 distinct postal codes."],
                   [False, True])
    assert isinstance(outcome, Delivered)
    first, second = outcome.context.reviews
    assert first.verdicts[0].verdict == "FALSE"
    # The claim answers the question, but its listing count is no count of kindergartens,
    # and measuring the target directly finds 25 sites.
    assert [(i.level, i.route) for i in first.issues] == [("knowledge", "inference"), ("knowledge", "target")]
    # The validator queried the site-level evidence itself, so the ref is its own.
    assert listing_postcodes("Jurong West") in [r.spec for r in first.verdicts[0].evidence]
    assert second.verdicts[0].verdict == "TRUE"
    # The revised claim cites the new site-level step that the Answering side registered.
    assert outcome.answer.claims[0].evidence == ["s2", "s3"]


def test_a_count_that_is_right_by_coincidence_is_still_unsupported(tmp_path):
    outcome = _run(tmp_path, "Jurong East", ["Jurong East has 8 kindergartens."], [False])
    report = outcome.context.reviews[0]
    assert report.verdicts[0].verdict == "FALSE"
    # Only the inference fails. Measuring the target confirms 8 sites, so the number is right
    # by coincidence and still unsupported by the evidence the answer cites.
    assert [(i.level, i.route) for i in report.issues] == [("knowledge", "inference")]


def test_a_listing_count_that_does_not_answer_the_question_fails_at_the_information_level(tmp_path):
    outcome = _run(tmp_path, "Jurong West", ["Jurong West has 29 kindergarten listings."], [False])
    report = outcome.context.reviews[0]
    # True and supported, but it reports listings while the question asks for kindergartens.
    assert [(i.level, i.route) for i in report.issues] == [("information", None)]
