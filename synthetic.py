"""Tiny, fully synthetic MedDRA-like / SNOMED-like world so the tests run without any licensed data."""
from __future__ import annotations
import numpy as np

from .model import Concept, Terminology

# (MedDRA PT, SNOMED label, SNOMED synonym or "", system)
PAIRS = [
    ("Headache", "Headache", "", "nervous"), ("Dizziness", "Dizziness", "Light-headedness", "nervous"),
    ("Somnolence", "Drowsiness", "Sleepiness", "nervous"), ("Seizure", "Convulsion", "Fit", "nervous"),
    ("Insomnia", "Insomnia", "Sleeplessness", "nervous"), ("Tinnitus", "Tinnitus", "Ringing in ears", "nervous"),
    ("Myocardial infarction", "Acute myocardial infarction", "Heart attack", "cardiac"),
    ("Tachycardia", "Rapid heart rate", "", "cardiac"), ("Bradycardia", "Slow heart rate", "", "cardiac"),
    ("Palpitations", "Palpitations", "", "cardiac"), ("Hypertension", "Hypertensive disorder", "High blood pressure", "cardiac"),
    ("Hypotension", "Hypotensive disorder", "Low blood pressure", "cardiac"),
    ("Oedema peripheral", "Peripheral edema", "", "cardiac"),
    ("Nausea", "Nausea", "", "gastro"), ("Vomiting", "Vomiting", "Emesis", "gastro"),
    ("Diarrhoea", "Diarrhea", "", "gastro"), ("Constipation", "Constipation", "", "gastro"),
    ("Abdominal pain", "Pain in abdomen", "Stomachache", "gastro"), ("Dry mouth", "Xerostomia", "", "gastro"),
    ("Stomatitis", "Stomatitis", "Mouth inflammation", "gastro"),
    ("Decreased appetite", "Loss of appetite", "Anorexia", "gastro"),
    ("Pruritus", "Itching of skin", "Itch", "skin"), ("Rash", "Skin rash", "Eruption", "skin"),
    ("Urticaria", "Urticaria", "Hives", "skin"), ("Alopecia", "Loss of hair", "Baldness", "skin"),
    ("Anaphylactic reaction", "Anaphylaxis", "", "immune"), ("Pyrexia", "Fever", "Febrile", "general"),
    ("Fatigue", "Fatigue", "Tiredness", "general"), ("Weight increased", "Weight gain", "", "general"),
    ("Anaemia", "Anemia", "", "blood"), ("Thrombocytopenia", "Thrombocytopenic disorder", "Low platelet count", "blood"),
    ("Epistaxis", "Nosebleed", "Bleeding from nose", "blood"),
    ("Hepatotoxicity", "Toxic liver disease", "Liver damage", "hepatic"), ("Renal failure", "Renal impairment", "Kidney failure", "renal"),
    ("Cough", "Cough", "", "resp"), ("Dyspnoea", "Dyspnea", "Shortness of breath", "resp"),
    ("Back pain", "Backache", "", "musculo"), ("Arthralgia", "Joint pain", "", "musculo"), ("Myalgia", "Muscle pain", "", "musculo"),
    ("Anxiety", "Anxiousness", "", "psych"), ("Depression", "Depressive disorder", "", "psych"),
    ("Conjunctivitis", "Conjunctivitis", "Pink eye", "eye"),
]
DISTRACTORS_SNOMED = [
    "Fracture of femur", "Appendicitis", "Asthma", "Otitis media", "Gout", "Osteoporosis", "Cataract", "Psoriasis",
    "Migraine with aura", "Pneumonia", "Sprain of ankle", "Hyperthyroidism", "Cholelithiasis", "Glaucoma",
    "Iron deficiency", "Urinary tract infection", "Bronchitis", "Eczema", "Gastritis", "Hernia of abdominal wall",
]
DISTRACTORS_MEDDRA = ["Fall", "Contusion", "Hyperhidrosis", "Hiccups", "Dysphagia", "Flatulence", "Malaise", "Chills"]
SYSTEMS = {"nervous": "Nervous system", "cardiac": "Cardiac and vascular", "gastro": "Gastrointestinal",
           "skin": "Skin", "immune": "Immune system", "general": "General", "blood": "Blood",
           "hepatic": "Hepatic", "renal": "Renal", "resp": "Respiratory", "musculo": "Musculoskeletal",
           "psych": "Psychiatric", "eye": "Eye"}


def build_world(seed: int = 0, drug_overlap: float = 0.8):
    """Returns (meddra, snomed, gold, drug_edges_meddra, drug_edges_snomed)."""
    rng = np.random.default_rng(seed)
    med, sno = Terminology("MedDRA"), Terminology("SNOMED CT")
    for key, name in SYSTEMS.items():
        med.add(Concept(f"soc_{key}", f"{name} disorders", kind="SOC"))
        sno.add(Concept(f"sg_{key}", f"Disorder of {name.lower()}", kind="group"))
    pools = {k: [f"DB{idx:05d}" for idx in range(i * 12, i * 12 + 12)] for i, k in enumerate(SYSTEMS)}
    gold: dict[str, set[str]] = {}
    de_m: dict[str, set[str]] = {}
    de_s: dict[str, set[str]] = {}
    for i, (pt, lab, syn, sysk) in enumerate(PAIRS):
        mid, sid = f"1{i:07d}", f"2{i:08d}"
        med.add(Concept(mid, pt, parents=[f"soc_{sysk}"], kind="PT"))
        sno.add(Concept(sid, lab, synonyms=[syn] if syn else [], parents=[f"sg_{sysk}"], kind="finding"))
        gold[mid] = {sid}
        base = list(rng.choice(pools[sysk], size=6, replace=False))
        de_m[mid] = set(base)
        de_s[sid] = {d for d in base if rng.random() < drug_overlap} | set(rng.choice(pools[sysk], size=1))
    for j, lab in enumerate(DISTRACTORS_SNOMED):
        sk = list(SYSTEMS)[j % len(SYSTEMS)]
        sid = f"3{j:08d}"
        sno.add(Concept(sid, lab, parents=[f"sg_{sk}"], kind="finding"))
        de_s[sid] = set(rng.choice(pools[sk], size=5, replace=False))
    for j, lab in enumerate(DISTRACTORS_MEDDRA):
        sk = list(SYSTEMS)[(j * 3) % len(SYSTEMS)]
        mid = f"4{j:07d}"
        med.add(Concept(mid, lab, parents=[f"soc_{sk}"], kind="PT"))
        de_m[mid] = set(rng.choice(pools[sk], size=5, replace=False))
    return med, sno, gold, de_m, de_s
