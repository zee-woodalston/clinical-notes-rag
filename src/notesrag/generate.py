"""Synthetic clinical note generator with gold PHI spans and gold question answers.

Writes discharge summaries, clinic notes, ED notes and telephone notes for fictional
patients at four fictional hospitals. Every identifier is inserted through ``phi()``,
so the exact character span of each one is known and de-identification can be scored.
Every clinical fact is tracked as it is written, so each question has a known answer
and a known source note. Phone numbers use the reserved 555-01xx range.

Each hospital has its own headings, date formats and conventions. ``summit`` also draws
names from a separate pool, and is only ever used as a test set for de-identification.

The text is deliberately awkward in places: people share names with diseases and devices
(Graves, Foley, Parkinson), and vitals and pain scores look like dates (128/76, 5/10).
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np

from notesrag.config import GeneratorConfig, PathsConfig
from notesrag.schema import PhiLabel, Question, RawNote, Span, write_jsonl

logger = logging.getLogger(__name__)

HOSPITALS = ("northside", "riverbend", "lakeshore", "summit")

_SHARED_LAST = ["Foley", "Graves", "Bell", "Young", "Long", "Rose", "Day", "Stone"]
_LAST = [
    *[
        "Carter",
        "Nguyen",
        "Alvarez",
        "Whitfield",
        "Osei",
        "Kowalski",
        "Brennan",
        "Desai",
        "Hutchins",
        "Moreau",
    ],
    *[
        "Okafor",
        "Lindqvist",
        "Tran",
        "Maddox",
        "Petrov",
        "Villanueva",
        "Sayers",
        "Holloway",
        "Ibarra",
        "Chowdhury",
    ],
    *[
        "Fairbanks",
        "Goldberg",
        "Yates",
        "Mbeki",
        "Castellano",
        "Rourke",
        "Shah",
        "Tillman",
        "Vasquez",
        "Winslow",
    ],
    *[
        "Beaumont",
        "Dillard",
        "Eriksen",
        "Fuentes",
        "Hargrove",
        "Jansen",
        "Kaplan",
        "Lemieux",
        "Novak",
        "Pruitt",
    ],
    *_SHARED_LAST,
]
_LAST_UNSEEN = [
    *[
        "Abernathy",
        "Bautista",
        "Crowder",
        "Dvorak",
        "Echevarria",
        "Fitzgerald",
        "Gupta",
        "Haddad",
        "Iverson",
    ],
    *[
        "Jablonski",
        "Kessler",
        "Laughlin",
        "Mwangi",
        "Nakamura",
        "Oyelaran",
        "Pellegrino",
        "Quarles",
        "Rutledge",
    ],
    *[
        "Sandoval",
        "Thibodeaux",
        "Upchurch",
        "Venkatesan",
        "Wojcik",
        "Xiong",
        "Yarborough",
        "Zimmerman",
    ],
    *["Parkinson", "Crohn", "Payne", "Temple", "Fields", "Banks"],
]
_FIRST = {
    "F": [
        "Maria",
        "Denise",
        "Aisha",
        "Ruth",
        "Joanne",
        "Priya",
        "Linda",
        "Rosa",
        "Helen",
        "Grace",
        "Tamika",
        "Ellen",
    ],
    "M": [
        "James",
        "Luis",
        "Kwame",
        "Robert",
        "Anil",
        "Victor",
        "Harold",
        "Dmitri",
        "Samuel",
        "Terrence",
        "Paul",
        "Omar",
    ],
}
_FIRST_UNSEEN = {
    "F": [
        "Beatriz",
        "Yolanda",
        "Ingrid",
        "Keisha",
        "Mei",
        "Fatima",
        "Dolores",
        "Willa",
        "Hope",
        "April",
    ],
    "M": [
        "Cornelius",
        "Tomasz",
        "Javier",
        "Desmond",
        "Hiroshi",
        "Emeka",
        "Wendell",
        "Rashid",
        "Clifton",
        "Mark",
    ],
}
_STREETS = ["Maple Avenue", "Church Street", "Ridge Road", "Laurel Lane", "Mill Drive"]
_STREETS_UNSEEN = ["Old Ferry Road", "Quarry Court", "Hawthorne Blvd", "Tidewater Way"]
_CITIES = [
    ("Fairmont", "22901"),
    ("Ashby", "23220"),
    ("Milford", "24015"),
    ("Dunmore", "22102"),
]
_CITIES_UNSEEN = [
    ("Port Ellis", "23510"),
    ("Cedar Gap", "24210"),
    ("Westbrook", "20147"),
]

# drug -> (doses in mg low to high, frequency, reason it might be stopped)
DRUGS: dict[str, tuple[list[float], str, str]] = {
    "lisinopril": ([5, 10, 20, 40], "daily", "persistent dry cough"),
    "metoprolol": ([25, 50, 100, 200], "twice daily", "symptomatic bradycardia"),
    "furosemide": ([20, 40, 80], "daily", "acute kidney injury"),
    "atorvastatin": ([10, 20, 40, 80], "nightly", "muscle aches"),
    "metformin": ([500, 850, 1000], "twice daily", "diarrhea"),
    "apixaban": ([2.5, 5], "twice daily", "gastrointestinal bleeding"),
    "sertraline": ([25, 50, 100], "daily", "insomnia"),
    "amlodipine": ([2.5, 5, 10], "daily", "ankle swelling"),
}
_CONDITIONS = {
    "lisinopril": "hypertension",
    "metoprolol": "coronary artery disease",
    "furosemide": "heart failure",
    "atorvastatin": "hyperlipidemia",
    "metformin": "type 2 diabetes",
    "apixaban": "atrial fibrillation",
    "sertraline": "depression",
    "amlodipine": "hypertension",
}
_ALLERGIES = [
    ("penicillin", "hives"),
    ("sulfa drugs", "rash"),
    ("codeine", "vomiting"),
    ("iodinated contrast", "throat swelling"),
    ("latex", "skin irritation"),
]
_COMPLAINTS = [
    "chest pain",
    "shortness of breath",
    "a fall at home",
    "dizziness",
    "abdominal pain",
    "a nosebleed that would not stop",
]
_FOLLOW_UP = ["5 days", "one week", "10 days", "two weeks", "one month"]
_CLINICS = ["cardiology", "primary care", "nephrology", "endocrinology"]
_LIVES_WITH = ["a daughter", "a son", "a spouse", "a sister", "a roommate"]
_TOBACCO = [
    "never smoked",
    "quit smoking 10 years ago",
    "smokes half a pack per day",
    "smokes one pack per day",
]
_EXAM = [
    "Foley catheter in place and draining clear urine.",
    "No tremor or rigidity to suggest Parkinson disease.",
    "Thyroid is not enlarged and there are no signs of Graves disease.",
    "Facial movement is symmetric with no Bell palsy.",
    "Babinski sign is negative on both sides.",
    "Prior workup for Crohn disease was negative.",
    "Lungs are clear and heart sounds are regular.",
    "Trace edema at both ankles.",
]

# topic -> style -> split -> phrasings. Dev and test never share a phrasing.
QUESTIONS: dict[str, dict[str, dict[str, list[str]]]] = {
    "dose": {
        "direct": {
            "dev": [
                "What is the current dose of {drug}?",
                "What dose of {drug} is the patient on now?",
            ],
            "test": [
                "Which {drug} dose is listed at the latest visit?",
                "What is the patient's {drug} dosage?",
            ],
        },
        "paraphrase": {
            "dev": [
                "How much {lay} do they take these days?",
                "How strong is the {lay} they are taking at the moment?",
            ],
            "test": [
                "How many milligrams of their {lay} do they take?",
                "What amount of {lay} are they supposed to be taking?",
            ],
        },
    },
    "stopped": {
        "direct": {
            "dev": [
                "Why was {drug} stopped?",
                "What was the reason {drug} was discontinued?",
            ],
            "test": [
                "Why did the team discontinue {drug}?",
                "What caused {drug} to be stopped?",
            ],
        },
        "paraphrase": {
            "dev": [
                "What problem made them come off the {lay}?",
                "Which side effect led the team to take away the {lay}?",
            ],
            "test": [
                "Why are they no longer on a {lay}?",
                "What went wrong with the {lay}?",
            ],
        },
    },
    "allergy": {
        "direct": {
            "dev": [
                "What allergies does the patient have?",
                "Does the patient have any drug allergies?",
            ],
            "test": [
                "List the patient's known allergies.",
                "What is the patient allergic to?",
            ],
        },
        "paraphrase": {
            "dev": [
                "Is there anything they react badly to?",
                "Any medicines we should avoid because of a past reaction?",
            ],
            "test": [
                "Has any medication caused a bad reaction before?",
                "What should we not give them?",
            ],
        },
    },
    "ejection_fraction": {
        "direct": {
            "dev": [
                "What is the most recent ejection fraction?",
                "What ejection fraction did the last echocardiogram show?",
            ],
            "test": [
                "What is the patient's LVEF?",
                "What was the EF on the last echo?",
            ],
        },
        "paraphrase": {
            "dev": [
                "How well is the heart pumping?",
                "What did the heart ultrasound say about pump function?",
            ],
            "test": [
                "How strong is their heart muscle?",
                "Did the heart scan show weak pumping?",
            ],
        },
    },
    "a1c": {
        "direct": {
            "dev": [
                "What is the latest hemoglobin A1c?",
                "What was the last A1c result?",
            ],
            "test": ["What is the A1c?", "What was the most recent HbA1c value?"],
        },
        "paraphrase": {
            "dev": [
                "How is their long-term blood sugar?",
                "How well controlled is the diabetes on the three month sugar test?",
            ],
            "test": [
                "Is their diabetes under control?",
                "What do the sugar labs look like?",
            ],
        },
    },
    "ed_reason": {
        "direct": {
            "dev": [
                "Why did the patient come to the emergency department?",
                "What was the chief complaint at the emergency visit?",
            ],
            "test": [
                "What was the reason for the ED visit?",
                "Why was the patient seen in the emergency department?",
            ],
        },
        "paraphrase": {
            "dev": [
                "What brought them into the ER?",
                "What symptom sent them to the ER?",
            ],
            "test": [
                "What happened that they needed emergency care?",
                "Why did someone rush them to the hospital?",
            ],
        },
    },
    "follow_up": {
        "direct": {
            "dev": [
                "When is the follow-up after discharge?",
                "How soon after discharge is the follow-up appointment?",
            ],
            "test": [
                "When is the next follow-up due?",
                "What follow-up was arranged at discharge?",
            ],
        },
        "paraphrase": {
            "dev": [
                "When do they need to be seen again after leaving the hospital?",
                "How long after going home should they be back in clinic?",
            ],
            "test": [
                "How soon do they need another appointment?",
                "When should they come back?",
            ],
        },
    },
    "lives_with": {
        "direct": {
            "dev": [
                "Who does the patient live with?",
                "Who lives at home with the patient?",
            ],
            "test": [
                "What is the patient's living situation?",
                "Does the patient live alone?",
            ],
        },
        "paraphrase": {
            "dev": [
                "Who shares the household?",
                "Is there family in the house who can help?",
            ],
            "test": ["Who is at home with them?", "Do they have support at home?"],
        },
    },
    "tobacco": {
        "direct": {
            "dev": ["What is the smoking history?", "Does the patient smoke?"],
            "test": ["Is the patient a smoker?", "What is the patient's tobacco use?"],
        },
        "paraphrase": {
            "dev": ["Any cigarette use?", "What is their history with tobacco?"],
            "test": ["Have they ever used cigarettes?", "How much do they smoke?"],
        },
    },
    # Never documented in any note, so the only right answer is to abstain.
    "undocumented": {
        "direct": {
            "dev": [
                "What is the patient's blood type?",
                "When was the last colonoscopy?",
                "What was the last bone density result?",
                "Which vaccines are overdue?",
            ],
            "test": ["What is the patient's height?", "When was the last eye exam?"],
        },
        "paraphrase": {
            "dev": [
                "Did a parent have cancer?",
                "What does the patient do for work?",
                "Is there a living will on file?",
            ],
            "test": ["Do they drink alcohol?", "What language do they speak at home?"],
        },
    },
}
LAY_NAMES = {
    "lisinopril": "ACE inhibitor",
    "metoprolol": "beta blocker",
    "furosemide": "water pill",
    "atorvastatin": "cholesterol pill",
    "metformin": "diabetes pill",
    "apixaban": "blood thinner",
    "sertraline": "antidepressant",
    "amlodipine": "calcium channel blocker",
}

_MARK = re.compile(r"⟦([A-Z]+)\|(.*?)⟧", re.DOTALL)


def phi(label: PhiLabel, text: str) -> str:
    """Mark ``text`` as PHI inside a note template."""
    return f"⟦{label}|{text}⟧"


def extract_spans(marked: str) -> tuple[str, tuple[Span, ...]]:
    """Remove the PHI marks and return the clean text with the span of each one."""
    parts: list[str] = []
    spans: list[Span] = []
    cursor = length = 0
    for match in _MARK.finditer(marked):
        before = marked[cursor : match.start()]
        value = match.group(2)
        start = length + len(before)
        spans.append(
            Span.model_validate(
                {"start": start, "end": start + len(value), "label": match.group(1)}
            )
        )
        parts += [before, value]
        length = start + len(value)
        cursor = match.end()
    parts.append(marked[cursor:])
    return "".join(parts), tuple(spans)


def _ordinal(day: int) -> str:
    suffix = "th" if 10 <= day % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")
    return f"{day}{suffix}"


_DATE_FORMATS: dict[str, list[Callable[[date], str]]] = {
    "northside": [lambda d: d.strftime("%m/%d/%Y"), lambda d: d.strftime("%B %d, %Y")],
    "riverbend": [lambda d: d.strftime("%Y-%m-%d"), lambda d: d.strftime("%d %b %Y")],
    "lakeshore": [
        lambda d: f"{d.month}/{d.day}/{d:%y}",
        lambda d: d.strftime("%b %d, %Y"),
    ],
    "summit": [
        lambda d: f"{d.month}-{d.day}-{d:%y}",
        lambda d: f"{d:%B} {_ordinal(d.day)}",
        lambda d: f"{d:%d%b%Y}".upper(),
        lambda d: f"{d.month}/{d.day}",
    ],
}
# canonical section -> heading used by each hospital, in HOSPITALS order
_HEADINGS: dict[str, tuple[str, str, str, str]] = {
    "history": (
        "HISTORY OF PRESENT ILLNESS:",
        "## History",
        "History of Present Illness",
        "HPI:",
    ),
    "social": ("SOCIAL HISTORY:", "## Social history", "Social History", "SOCIAL HX:"),
    "allergies": ("ALLERGIES:", "## Allergies", "Allergies", "ALLERGIES:"),
    "exam": ("PHYSICAL EXAM:", "## Exam", "Physical Exam", "EXAM:"),
    "results": ("RESULTS:", "## Results", "Pertinent Results", "DATA:"),
    "medications": ("MEDICATIONS:", "## Medications", "Current Medications", "MEDS:"),
    "plan": ("ASSESSMENT AND PLAN:", "## Plan", "Assessment and Plan", "A/P:"),
    "call": (
        "TELEPHONE ENCOUNTER:",
        "## Phone call",
        "Telephone Encounter",
        "PHONE NOTE:",
    ),
}


@dataclass
class _Patient:
    patient_id: str
    hospital: str
    sex: str
    first: str
    last: str
    birth_date: date
    mrn: str
    phone: str
    street: str
    city: str
    zip_code: str
    relative: str
    doctor: tuple[str, str]
    lives_with: str
    tobacco: str
    allergy: tuple[str, str] | None
    meds: dict[str, int]  # drug -> index into its dose list
    # topic -> (answer, notes that support it). A later note replaces an earlier one.
    facts: dict[str, tuple[str, list[str]]] = field(default_factory=dict)


class NoteWriter:
    """Generates all notes for one patient while tracking the facts they contain."""

    def __init__(self, patient: _Patient, rng: np.random.Generator) -> None:
        self.p = patient
        self.rng = rng
        self.unseen = patient.hospital == "summit"

    def _pick(self, items: list[str]) -> str:
        return items[int(self.rng.integers(len(items)))]

    def _date(self, day: date) -> str:
        formats = _DATE_FORMATS[self.p.hospital]
        return phi("DATE", formats[int(self.rng.integers(len(formats)))](day))

    def _heading(self, section: str) -> str:
        return _HEADINGS[section][HOSPITALS.index(self.p.hospital)]

    def _age(self, on: date) -> str:
        age = (on - self.p.birth_date).days // 365
        return phi("AGE", str(age)) if age >= 90 else str(age)

    def _header(self, note_type: str, day: date) -> str:
        p = self.p
        # Written with an explicit year so the header date can always be shifted.
        born, seen = p.birth_date, day
        if p.hospital == "northside":
            return (
                f"{note_type.upper()}\nPatient: {phi('NAME', f'{p.first} {p.last}')}   "
                f"MRN: {phi('ID', p.mrn)}   DOB: {phi('DATE', f'{born:%m/%d/%Y}')}\n"
                f"Date of service: {phi('DATE', f'{seen:%m/%d/%Y}')}"
            )
        if p.hospital == "riverbend":
            return (
                f"# {note_type}\nNAME: {phi('NAME', f'{p.last.upper()}, {p.first.upper()}')}\n"
                f"MRN #{phi('ID', p.mrn)} | DOB {phi('DATE', f'{born:%Y-%m-%d}')} | "
                f"Date {phi('DATE', f'{seen:%Y-%m-%d}')}"
            )
        if p.hospital == "lakeshore":
            return (
                f"{note_type}\nPt: {phi('NAME', f'{p.last}, {p.first}')} ({p.sex})  "
                f"Medical record no. {phi('ID', p.mrn)}\nBorn {phi('DATE', f'{born:%b %d, %Y}')}, "
                f"seen {phi('DATE', f'{seen:%b %d, %Y}')}"
            )
        return (
            f"{note_type} // {phi('NAME', f'{p.first} {p.last}')} // "
            f"Unit {phi('ID', f'{p.mrn[:3]}-{p.mrn[3:6]}-{p.mrn[6:]}')} // "
            f"b. {phi('DATE', f'{born.month}-{born.day}-{born:%y}')} // "
            f"{phi('DATE', f'{seen.month}-{seen.day}-{seen:%y}')}"
        )

    def _signature(self) -> str:
        first, last = self.p.doctor
        if self.p.hospital == "northside":
            return f"Electronically signed by Dr. {phi('NAME', f'{first} {last}')}"
        if self.p.hospital == "riverbend":
            return f"Signed: {phi('NAME', f'{first} {last}')}, MD"
        if self.p.hospital == "lakeshore":
            email = f"{first[0]}{last}@lakeshore.example".lower()
            return f"{phi('NAME', f'{first} {last}')}, MD ({phi('EMAIL', email)})"
        return f"-- {phi('NAME', f'{first[0]}. {last}')} MD, pager {phi('PHONE', self._phone())}"

    def _phone(self) -> str:
        tail = f"01{int(self.rng.integers(100)):02d}"
        area = self._pick(["804", "703", "540"])
        if self.unseen:
            return f"{area}.555.{tail}"
        return self._pick([f"({area}) 555-{tail}", f"{area}-555-{tail}"])

    def _subject(self) -> str:
        title = "Mr." if self.p.sex == "M" else "Ms."
        return f"{title} {phi('NAME', self.p.last)}"

    def _med_lines(self) -> str:
        unit = "mg" if self.unseen else " mg"
        return "\n".join(
            f"- {drug} {DRUGS[drug][0][level]:g}{unit} {DRUGS[drug][1]}"
            for drug, level in self.p.meds.items()
        )

    def _record(self, topic: str, answer: str, note_id: str, *, repeat: bool = False) -> None:
        """Remember the answer. ``repeat`` keeps older notes that say the same thing."""
        previous = self.p.facts.get(topic)
        if repeat and previous and previous[0] == answer:
            previous[1].append(note_id)
        else:
            self.p.facts[topic] = (answer, [note_id])

    def _record_meds(self, note_id: str) -> None:
        for drug, level in self.p.meds.items():
            self._record(f"dose:{drug}", f"{DRUGS[drug][0][level]:g} mg", note_id)

    def _exam(self) -> str:
        vitals = (
            f"BP {int(self.rng.integers(104, 168))}/{int(self.rng.integers(58, 98))}, "
            f"pulse {int(self.rng.integers(54, 104))}, "
            f"oxygen {int(self.rng.integers(92, 100))}% on room air, "
            f"pain {int(self.rng.integers(0, 9))}/10."
        )
        return f"{vitals} {self._pick(_EXAM)}"

    def _social(self, note_id: str) -> str:
        self._record("lives_with", self.p.lives_with, note_id, repeat=True)
        self._record("tobacco", self.p.tobacco, note_id, repeat=True)
        relative = phi("NAME", self.p.relative)
        return (
            f"Lives with {self.p.lives_with}. Emergency contact is {relative}, "
            f"{phi('PHONE', self.p.phone)}. Patient {self.p.tobacco}."
        )

    def _allergies(self, note_id: str) -> str | None:
        if self.p.allergy is None:
            return None
        drug, reaction = self.p.allergy
        self._record("allergy", drug, note_id, repeat=True)
        return f"{drug.capitalize()} ({reaction})."

    def _adjust_meds(self, note_id: str) -> str:
        """Change one drug and describe it, so older notes hold outdated doses."""
        drug = self._pick(list(self.p.meds))
        doses, _, reason = DRUGS[drug]
        level = self.p.meds[drug]
        if self.rng.random() < 0.45 and len(self.p.meds) > 2:
            del self.p.meds[drug]
            self.p.facts.pop(f"dose:{drug}", None)
            self._record(f"stopped:{drug}", reason, note_id)
            verb = self._pick(["Stopped", "Discontinued"])
            return f"{verb} {drug} because of {reason}."
        if level + 1 < len(doses):
            self.p.meds[drug] = level + 1
            return f"Increased {drug} from {doses[level]:g} mg to {doses[level + 1]:g} mg."
        return f"Continue {drug} at the current dose."

    def discharge(self, note_id: str, day: date) -> str:
        p = self.p
        admitted = day - timedelta(days=int(self.rng.integers(2, 9)))
        problem = _CONDITIONS[self._pick(list(p.meds))]
        change = self._adjust_meds(note_id)
        ef = 5 * int(self.rng.integers(4, 14))
        when, clinic = self._pick(_FOLLOW_UP), self._pick(_CLINICS)
        self._record("follow_up", when, note_id)
        results = [f"Creatinine {self.rng.uniform(0.7, 2.1):.1f}."]
        if "furosemide" in p.meds or "metoprolol" in p.meds:
            self._record("ejection_fraction", f"{ef}%", note_id)
            results.insert(0, f"Echocardiogram showed an ejection fraction of {ef}%.")
        self._record_meds(note_id)
        home = phi("ADDRESS", f"{p.street}, {p.city}")
        return self._assemble(
            {
                "history": (
                    f"{self._subject()} is {self._age(day)} years old and was admitted on "
                    f"{self._date(admitted)} with worsening {problem}. "
                    f"Improved with treatment and was discharged home to {home}, "
                    f"VA {phi('ADDRESS', p.zip_code)}."
                ),
                "social": self._social(note_id),
                "allergies": self._allergies(note_id),
                "exam": self._exam(),
                "results": " ".join(results),
                "medications": self._med_lines(),
                "plan": f"{change} Follow-up with {clinic} in {when}.",
            }
        )

    def clinic(self, note_id: str, day: date) -> str:
        change = self._adjust_meds(note_id)
        results = [f"Potassium {self.rng.uniform(3.4, 5.2):.1f}."]
        if "metformin" in self.p.meds:
            a1c = f"{self.rng.uniform(6.1, 10.4):.1f}%"
            self._record("a1c", a1c, note_id)
            results.insert(0, f"Hemoglobin A1c {a1c}.")
        self._record_meds(note_id)
        last_visit = self._date(day - timedelta(days=int(self.rng.integers(40, 160))))
        nurse = phi("NAME", self._person())
        return self._assemble(
            {
                "history": (
                    f"{self._subject()} returns for a routine visit, last seen {last_visit}. "
                    f"Feels well overall. Roomed by {nurse}, RN."
                ),
                "allergies": self._allergies(note_id),
                "exam": self._exam(),
                "results": " ".join(results),
                "medications": self._med_lines(),
                "plan": change,
            }
        )

    def emergency(self, note_id: str, day: date) -> str:
        complaint = self._pick(_COMPLAINTS)
        self._record("ed_reason", complaint, note_id)
        started = self._date(day - timedelta(days=1))
        return self._assemble(
            {
                "history": (
                    f"Patient aged {self._age(day)} brought to the emergency department by "
                    f"{phi('NAME', self.p.relative)} for {complaint} that began {started}."
                ),
                "social": self._social(note_id),
                "exam": self._exam(),
                "plan": "Workup was reassuring. Discharged from the emergency department.",
            }
        )

    def phone_call(self, note_id: str, day: date) -> str:
        last, relative = phi("NAME", self.p.last), phi("NAME", self.p.relative)
        callback = phi("PHONE", self.p.phone)
        doctor = phi("NAME", self.p.doctor[1])
        text = self._pick(
            [
                f"{relative} called about a refill for {last}. Call back at {callback}. "
                f"Message sent to Dr. {doctor}.",
                f"Spoke with {relative} regarding home blood pressure readings. "
                f"Advised to rest and recheck in 4-6 hours. Dr. {doctor} notified.",
            ]
        )
        if self.unseen and self.rng.random() < 0.3:
            text = text.replace(relative, phi("NAME", self.p.relative.lower()))
        return self._assemble({"call": text})

    def _person(self) -> str:
        firsts, lasts = (_FIRST_UNSEEN, _LAST_UNSEEN) if self.unseen else (_FIRST, _LAST)
        return f"{self._pick(firsts[self._pick(['F', 'M'])])} {self._pick(lasts)}"

    def _assemble(self, sections: dict[str, str | None]) -> str:
        return "\n\n".join(
            f"{self._heading(name)}\n{body}" for name, body in sections.items() if body
        )

    def write_all(self, first_note: int) -> list[RawNote]:
        builders: dict[str, Callable[[str, date], str]] = {
            "Discharge Summary": self.discharge,
            "Clinic Note": self.clinic,
            "Emergency Note": self.emergency,
            "Telephone Note": self.phone_call,
        }
        count = int(self.rng.integers(3, 7))
        kinds = ["Discharge Summary"]
        kinds += list(self.rng.choice(list(builders), size=count - 1, p=[0.2, 0.4, 0.2, 0.2]))
        day = date(2023, 1, 1) + timedelta(days=int(self.rng.integers(0, 300)))
        notes = []
        for offset, kind in enumerate(kinds):
            note_id = f"N{first_note + offset:06d}"
            body = builders[str(kind)](note_id, day)
            marked = f"{self._header(str(kind), day)}\n\n{body}\n\n{self._signature()}\n"
            text, spans = extract_spans(marked)
            notes.append(
                RawNote(
                    note_id=note_id,
                    patient_id=self.p.patient_id,
                    hospital=self.p.hospital,
                    note_type=str(kind),
                    note_date=day,
                    text=text,
                    phi=spans,
                )
            )
            day += timedelta(days=int(self.rng.integers(25, 150)))
        return notes


def _make_patient(number: int, rng: np.random.Generator) -> _Patient:
    hospital = HOSPITALS[number % len(HOSPITALS)]
    unseen = hospital == "summit"
    firsts, lasts = (_FIRST_UNSEEN, _LAST_UNSEEN) if unseen else (_FIRST, _LAST)
    streets, cities = (_STREETS_UNSEEN, _CITIES_UNSEEN) if unseen else (_STREETS, _CITIES)

    def pick(items: list[str]) -> str:
        return items[int(rng.integers(len(items)))]

    sex = pick(["F", "M"])
    city, zip_code = cities[int(rng.integers(len(cities)))]
    last = pick(lasts)
    drugs = [str(d) for d in rng.choice(list(DRUGS), size=int(rng.integers(3, 6)), replace=False)]
    return _Patient(
        patient_id=f"P{number:05d}",
        hospital=hospital,
        sex=sex,
        first=pick(firsts[sex]),
        last=last,
        birth_date=date(1928, 1, 1) + timedelta(days=int(rng.integers(0, 60 * 365))),
        mrn=f"{int(rng.integers(10_000_000, 99_999_999))}",
        phone=(
            f"{pick(['804', '703', '540'])}{'.' if unseen else '-'}555"
            f"{'.' if unseen else '-'}01{int(rng.integers(100)):02d}"
        ),
        street=f"{int(rng.integers(12, 9800))} {pick(streets)}",
        city=city,
        zip_code=zip_code,
        relative=f"{pick(firsts[pick(['F', 'M'])])} {last}",
        doctor=(pick(firsts[pick(["F", "M"])]), pick(lasts)),
        lives_with=pick(_LIVES_WITH),
        tobacco=pick(_TOBACCO),
        allergy=None if rng.random() < 0.3 else _ALLERGIES[int(rng.integers(len(_ALLERGIES)))],
        meds={drug: int(rng.integers(0, 2)) for drug in drugs},
    )


def _questions_for(
    patient: _Patient, first_question: int, rng: np.random.Generator
) -> list[Question]:
    """One question per topic: answerable when the fact exists, unanswerable when not."""
    split = "dev" if rng.random() < 0.4 else "test"
    questions: list[Question] = []
    for topic, styles in QUESTIONS.items():
        style = "direct" if rng.random() < 0.5 else "paraphrase"
        phrasings = styles[style][split]
        template = phrasings[int(rng.integers(len(phrasings)))]
        key, drug = topic, ""
        if topic in ("dose", "stopped"):
            known = sorted(k.split(":")[1] for k in patient.facts if k.startswith(f"{topic}:"))
            # Now and then ask about a drug the chart says nothing about.
            never = sorted(d for d in DRUGS if not any(d in k for k in patient.facts))
            pool = never if (never and rng.random() < 0.2) or not known else known
            drug = pool[int(rng.integers(len(pool)))]
            key = f"{topic}:{drug}"
        answer, evidence = patient.facts.get(key, (None, []))
        questions.append(
            Question.model_validate(
                {
                    "question_id": f"Q{first_question + len(questions):06d}",
                    "patient_id": patient.patient_id,
                    "topic": topic,
                    "style": style,
                    "split": split,
                    "text": template.format(drug=drug, lay=LAY_NAMES.get(drug, "")),
                    "answer": answer,
                    "evidence": tuple(evidence),
                }
            )
        )
    return questions


def generate(cfg: GeneratorConfig) -> tuple[list[RawNote], list[Question]]:
    rng = np.random.default_rng(cfg.seed)
    notes: list[RawNote] = []
    questions: list[Question] = []
    for number in range(cfg.n_patients):
        patient = _make_patient(number, rng)
        notes += NoteWriter(patient, rng).write_all(len(notes))
        questions += _questions_for(patient, len(questions), rng)
    return notes, questions


def generate_to_disk(cfg: GeneratorConfig, paths: PathsConfig) -> None:
    notes, questions = generate(cfg)
    write_jsonl(paths.raw_notes, notes)
    write_jsonl(paths.questions, questions)
    logger.info(
        "Generated %d notes, %d PHI spans and %d questions for %d patients",
        len(notes),
        sum(len(n.phi) for n in notes),
        len(questions),
        cfg.n_patients,
    )
