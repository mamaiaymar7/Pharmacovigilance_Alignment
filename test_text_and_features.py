import math

from pharmaalign.features import MIN_DRUGS, sim_drug, sim_lex, sim_str
from pharmaalign.text import name_sim, normalize


def test_normalize_spelling_and_tags():
    assert normalize("Diarrhoea") == normalize("Diarrhea")
    assert normalize("Anaemia (disorder)") == normalize("anemia")


def test_name_sim_orders_correctly():
    assert name_sim("Oedema peripheral", "Peripheral edema") > name_sim("Oedema peripheral", "Fracture of femur")
    assert name_sim("Cough", "Cough") == 1.0


def test_sim_lex_uses_synonyms(world):
    med, sno, gold, _, _ = world
    mid = next(m for m, c in med.concepts.items() if c.label == "Myocardial infarction")
    sid = next(iter(gold[mid]))
    wrong = next(i for i, c in sno.concepts.items() if c.label == "Fracture of femur")
    assert sim_lex(med, sno, mid, sid) > sim_lex(med, sno, mid, wrong)


def test_sim_str_matches_parents(world):
    med, sno, gold, _, _ = world
    mid = next(m for m, c in med.concepts.items() if c.label == "Nausea")
    sid = next(iter(gold[mid]))
    other = next(i for i, c in sno.concepts.items() if c.label == "Fracture of femur")
    assert sim_str(med, sno, mid, sid) >= sim_str(med, sno, mid, other)


def test_sim_drug_masking_and_cosine():
    a = {"d1": 1.0, "d2": 1.0, "d3": 1.0}
    assert math.isnan(sim_drug({"d1": 1.0, "d2": 1.0}, a))        # < 3 drugs -> undefined
    assert math.isnan(sim_drug(None, a))
    assert abs(sim_drug(a, dict(a)) - 1.0) < 1e-9
    assert sim_drug(a, {"x1": 1.0, "x2": 1.0, "x3": 1.0}) == 0.0
    assert MIN_DRUGS == 3
