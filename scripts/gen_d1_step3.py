#!/usr/bin/env python3
"""Step 3: Expand D1 candidates to 3,600 with domain balance.

Strategy:
- Keep existing 1,137 but cap multi_hop at 540 (cut lowest-quality 259)
- Generate ~170 new questions per domain for 16 domains = ~2,720
- Merge to ~3,600 total with no domain > 15%
- Use parametric generation + hand-crafted professional exam questions

Output: data/questions/raw/d1_candidates.jsonl (overwritten)
"""

import json, random, math, itertools
from pathlib import Path
from collections import Counter

random.seed(2026)
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "questions" / "raw" / "d1_candidates.jsonl"

# ── Load existing ────────────────────────────────────────────────────
existing = [json.loads(l) for l in open(OUT) if l.strip()]
print(f"Loaded {len(existing)} existing candidates")

# Cap multi_hop at 540 (random sample to preserve diversity)
mh = [r for r in existing if r["metadata"]["domain"] == "multi_hop"]
other = [r for r in existing if r["metadata"]["domain"] != "multi_hop"]
random.shuffle(mh)
mh_kept = mh[:540]
base = other + mh_kept
print(f"After capping multi_hop: {len(base)} (kept {len(mh_kept)} multi_hop, {len(other)} other)")

# ── New question generators per domain ───────────────────────────────

NEW = []

def q(question, correct, wrongs, domain, subcat="mmlu_pro", rationale="Domain-specific knowledge."):
    NEW.append({"question": question, "correct_answer": correct,
                "choices": wrongs + [correct], "metadata": {"domain": domain, "source": "generated_v3"},
                "subcategory": subcat, "design_rationale": rationale})

# --- Materials Science (170) ---
# Mohs hardness scale
minerals = [("Talc",1),("Gypsum",2),("Calcite",3),("Fluorite",4),("Apatite",5),
            ("Orthoclase",6),("Quartz",7),("Topaz",8),("Corundum",9),("Diamond",10)]
for name, h in minerals:
    q(f"What is the Mohs hardness of {name}?", f"{h}",
      [f"{max(1,h-1)}", f"{min(10,h+1)}", f"{max(1,h-2)}"],
      "materials_science", "triviaqa", f"Mohs scale: {name}={h}. Close ±1 distractors.")

# Melting points of metals
metals_mp = [("Aluminum",660),("Copper",1085),("Iron",1538),("Gold",1064),("Silver",962),
             ("Zinc",420),("Lead",327),("Tin",232),("Nickel",1455),("Titanium",1668),
             ("Tungsten",3422),("Platinum",1768),("Chromium",1907),("Cobalt",1495),("Manganese",1246)]
for name, mp in metals_mp:
    q(f"What is the melting point of {name}?", f"{mp}°C",
      [f"{mp-80}°C", f"{mp+120}°C", f"{mp-200}°C"],
      "materials_science", "triviaqa", f"{name} melts at {mp}°C. Close distractors.")

# Density of metals
metals_dens = [("Aluminum",2.70),("Copper",8.96),("Iron",7.87),("Gold",19.32),("Silver",10.49),
               ("Lead",11.34),("Titanium",4.51),("Zinc",7.13),("Nickel",8.91),("Tin",7.31)]
for name, d in metals_dens:
    q(f"What is the density of {name} in g/cm³?", f"{d}",
      [f"{round(d*0.7,2)}", f"{round(d*1.3,2)}", f"{round(d+3,2)}"],
      "materials_science", "triviaqa", f"Density of {name}={d} g/cm³.")

# Crystal structures
crystals = [("Aluminum","FCC"),("Iron (room temp)","BCC"),("Copper","FCC"),("Zinc","HCP"),
            ("Gold","FCC"),("Titanium","HCP"),("Silver","FCC"),("Chromium","BCC"),
            ("Magnesium","HCP"),("Tungsten","BCC")]
for name, struct in crystals:
    others = [s for s in ["FCC","BCC","HCP","Simple cubic"] if s != struct]
    q(f"What crystal structure does {name} have?", struct, others[:3],
      "materials_science", "mmlu_pro", f"{name}={struct}. Requires specific metallurgy knowledge.")

# Alloy compositions
alloys = [("Brass","Copper + Zinc",["Copper + Tin","Iron + Carbon","Nickel + Chromium"]),
          ("Bronze","Copper + Tin",["Copper + Zinc","Iron + Nickel","Aluminum + Silicon"]),
          ("Steel","Iron + Carbon",["Iron + Nickel","Iron + Zinc","Iron + Copper"]),
          ("Stainless steel","Iron + Chromium + Carbon",["Iron + Zinc","Iron + Tin","Iron + Aluminum"]),
          ("Solder (traditional)","Tin + Lead",["Zinc + Lead","Copper + Silver","Iron + Tin"]),
          ("Pewter","Tin + Antimony + Copper",["Zinc + Lead","Iron + Tin","Silver + Copper"]),
          ("Nichrome","Nickel + Chromium",["Iron + Chromium","Copper + Nickel","Zinc + Chromium"]),
          ("Duralumin","Aluminum + Copper + Manganese",["Aluminum + Zinc","Aluminum + Iron","Aluminum + Tin"])]
for name, comp, wrongs in alloys:
    q(f"What are the main components of {name}?", comp, wrongs,
      "materials_science", "mmlu_pro", f"{name}={comp}.")

# Mechanical properties
q("What is typical Young's modulus of aluminum?","70 GPa",["200 GPa","30 GPa","120 GPa"],"materials_science","mmlu_pro","Steel=200GPa, Al=70GPa.")
q("What is typical tensile strength of copper?","210 MPa",["400 MPa","100 MPa","600 MPa"],"materials_science","mmlu_pro")
q("What is the thermal conductivity of copper?","~400 W/(m·K)",["~50 W/(m·K)","~200 W/(m·K)","~700 W/(m·K)"],"materials_science","mmlu_pro")
q("What is the electrical resistivity of silver?","~1.59 × 10⁻⁸ Ω·m",["~1.68 × 10⁻⁸ Ω·m","~2.44 × 10⁻⁸ Ω·m","~5.0 × 10⁻⁸ Ω·m"],"materials_science","mmlu_pro","Silver has lowest resistivity.")
for i in range(80):  # fill remaining with parametric
    m1, mp1 = random.choice(metals_mp)
    m2, mp2 = random.choice(metals_mp)
    while m1 == m2: m2, mp2 = random.choice(metals_mp)
    higher = m1 if mp1 > mp2 else m2
    q(f"Which has a higher melting point: {m1} or {m2}?", higher,
      [m1 if higher != m1 else m2, "They are approximately equal", "Neither — both are gases at room temperature"],
      "materials_science", "arc", f"{m1}={mp1}°C vs {m2}={mp2}°C.")

# --- Medical / Clinical (170) ---
# Normal vital sign ranges
vitals = [
    ("normal adult heart rate","60-100 bpm",["40-60 bpm","100-140 bpm","80-120 bpm"]),
    ("normal adult systolic blood pressure","< 120 mmHg",["< 80 mmHg","< 140 mmHg","< 160 mmHg"]),
    ("normal adult diastolic blood pressure","< 80 mmHg",["< 60 mmHg","< 90 mmHg","< 120 mmHg"]),
    ("normal adult respiratory rate","12-20 breaths/min",["6-10","20-30","30-40"]),
    ("normal adult body temperature","36.5-37.5°C",["35.0-36.0°C","37.5-38.5°C","38.0-39.0°C"]),
    ("normal adult SpO2","95-100%",["85-90%","90-95%","80-85%"]),
    ("normal fasting blood glucose","70-100 mg/dL",["50-70","100-140","140-200"]),
    ("normal serum sodium","135-145 mEq/L",["120-130","145-155","100-115"]),
    ("normal serum potassium","3.5-5.0 mEq/L",["1.5-3.0","5.0-7.0","7.0-9.0"]),
    ("normal platelet count","150,000-400,000/μL",["50,000-100,000","400,000-600,000","10,000-50,000"]),
    ("normal WBC count","4,500-11,000/μL",["1,000-3,000","11,000-20,000","20,000-50,000"]),
    ("normal hemoglobin (male)","13.5-17.5 g/dL",["10-12","8-10","18-22"]),
    ("normal PT (prothrombin time)","11-13.5 seconds",["5-8 seconds","15-20 seconds","20-30 seconds"]),
    ("normal BUN (blood urea nitrogen)","7-20 mg/dL",["1-5","20-40","40-80"]),
    ("normal creatinine (adult male)","0.7-1.3 mg/dL",["0.1-0.3","1.5-2.5","3.0-5.0"]),
]
for name, val, wrongs in vitals:
    q(f"What is the {name}?", val, wrongs, "medical", "mmlu_pro", f"Clinical reference range.")

# Drug classes and MOA
drugs = [
    ("metformin","Decreases hepatic glucose production",["Stimulates insulin secretion","Blocks glucose absorption","Increases renal glucose excretion"]),
    ("aspirin","Irreversibly inhibits COX-1 and COX-2",["Blocks H2 receptors","Inhibits ACE","Blocks calcium channels"]),
    ("omeprazole","Proton pump inhibitor (blocks H+/K+ ATPase)",["H2 receptor blocker","Antacid","Prostaglandin analog"]),
    ("atorvastatin","HMG-CoA reductase inhibitor",["ACE inhibitor","Beta blocker","Calcium channel blocker"]),
    ("lisinopril","ACE inhibitor",["ARB","Beta blocker","Diuretic"]),
    ("metoprolol","Beta-1 selective blocker",["Alpha blocker","ACE inhibitor","Calcium channel blocker"]),
    ("amlodipine","Calcium channel blocker",["Beta blocker","ACE inhibitor","Diuretic"]),
    ("warfarin","Vitamin K antagonist (inhibits clotting factors II, VII, IX, X)",["Direct thrombin inhibitor","Factor Xa inhibitor","Antiplatelet agent"]),
    ("amoxicillin","Inhibits bacterial cell wall synthesis (beta-lactam)",["Inhibits protein synthesis","Inhibits DNA synthesis","Disrupts cell membrane"]),
    ("ciprofloxacin","Inhibits bacterial DNA gyrase (fluoroquinolone)",["Inhibits cell wall synthesis","Inhibits folic acid synthesis","Inhibits protein synthesis"]),
]
for drug, moa, wrongs in drugs:
    q(f"What is the mechanism of action of {drug}?", moa, wrongs, "medical", "mmlu_pro", f"Pharmacology: {drug}.")

# Cranial nerves
cn = [("I","Olfactory","Smell"),("II","Optic","Vision"),("III","Oculomotor","Eye movement"),
      ("IV","Trochlear","Eye movement (superior oblique)"),("V","Trigeminal","Facial sensation + mastication"),
      ("VI","Abducens","Eye movement (lateral rectus)"),("VII","Facial","Facial expression + taste (anterior 2/3)"),
      ("VIII","Vestibulocochlear","Hearing + balance"),("IX","Glossopharyngeal","Taste (posterior 1/3) + gag reflex"),
      ("X","Vagus","Parasympathetic to thoracic/abdominal viscera"),
      ("XI","Accessory","Sternocleidomastoid + trapezius"),("XII","Hypoglossal","Tongue movement")]
for num, name, func in cn:
    others = [f"{n} ({nm})" for n, nm, f in cn if n != num]
    random.shuffle(others)
    q(f"Cranial nerve {num} ({name}) is responsible for?", func, others[:3],
      "medical", "mmlu_pro", f"CN {num}={name}={func}.")

# Disease-symptom associations
diseases = [
    ("Cushing's syndrome","Moon face, buffalo hump, central obesity, striae",["Weight loss, tachycardia, tremor","Jaundice, dark urine, pale stools","Joint pain, butterfly rash, fatigue"]),
    ("Addison's disease","Hyperpigmentation, hypotension, fatigue, salt craving",["Obesity, hypertension, hyperglycemia","Exophthalmos, tachycardia, weight loss","Polyuria, polydipsia, polyphagia"]),
    ("Graves' disease","Exophthalmos, tachycardia, weight loss, heat intolerance",["Cold intolerance, weight gain, fatigue","Moon face, central obesity","Joint pain, morning stiffness"]),
    ("Hypothyroidism","Cold intolerance, weight gain, fatigue, constipation, bradycardia",["Heat intolerance, weight loss, diarrhea","Polyuria, polydipsia","Butterfly rash, joint pain"]),
    ("Type 1 diabetes","Polyuria, polydipsia, polyphagia, weight loss in young patients",["Gradual weight gain, insulin resistance","Jaundice, abdominal pain","Joint swelling, morning stiffness"]),
]
for disease, symptoms, wrongs in diseases:
    q(f"What are the classic symptoms of {disease}?", symptoms, wrongs,
      "medical", "mmlu_pro", f"Clinical pattern recognition.")

# Fill remaining medical with anatomy/physiology
for i in range(80):
    cn_item = random.choice(cn)
    q(f"Which cranial nerve is CN {cn_item[0]}?", f"{cn_item[1]}",
      [random.choice([c[1] for c in cn if c[0] != cn_item[0]]) for _ in range(3)],
      "medical", "mmlu_pro", f"Cranial nerve identification.")

# --- Finance / Economics (170) ---
# Financial ratios
ratios = [
    ("Current ratio","Current Assets / Current Liabilities",["Total Assets / Total Liabilities","Net Income / Revenue","EBITDA / Interest Expense"]),
    ("Debt-to-equity ratio","Total Debt / Shareholders' Equity",["Total Assets / Total Equity","Net Income / Total Debt","Revenue / Equity"]),
    ("Gross profit margin","(Revenue - COGS) / Revenue",["Net Income / Revenue","EBITDA / Revenue","Operating Income / Total Assets"]),
    ("Return on assets (ROA)","Net Income / Total Assets",["Net Income / Equity","Revenue / Total Assets","EBITDA / Total Assets"]),
    ("Price-to-earnings (P/E)","Market Price per Share / Earnings per Share",["Total Revenue / Share Price","Dividend / Share Price","Book Value / Market Value"]),
    ("Dividend yield","Annual Dividends per Share / Price per Share",["P/E ratio","Earnings per share","Book value per share"]),
    ("Quick ratio","(Current Assets - Inventory) / Current Liabilities",["Current Assets / Current Liabilities","Cash / Total Liabilities","Revenue / Current Liabilities"]),
    ("Earnings per share (EPS)","Net Income / Outstanding Shares",["Revenue / Outstanding Shares","Total Assets / Outstanding Shares","Dividends / Outstanding Shares"]),
]
for name, formula, wrongs in ratios:
    q(f"What is the formula for {name}?", formula, wrongs, "finance", "mmlu_pro", f"Financial ratio definition.")

# Present value calculations
for fv, r, n in [(1000,5,5),(2000,3,10),(5000,8,3),(10000,4,7),(500,6,4),(3000,2,15),(1500,10,2),(4000,7,6),(800,9,8),(2500,1,20)]:
    pv = round(fv / (1+r/100)**n, 0)
    q(f"Present value of ${fv} in {n} years at {r}% discount rate?", f"~${pv:.0f}",
      [f"~${round(pv*0.8):.0f}", f"~${round(pv*1.3):.0f}", f"~${fv-fv*r*n/100:.0f}"],
      "finance", "arc", f"PV={fv}/(1+{r/100})^{n}={pv:.0f}.")

# Currency pairs and exchange concepts
q("What is 'arbitrage' in finance?","Exploiting price differences of the same asset in different markets for risk-free profit",["Buying stocks on margin","Long-term investing","Short selling"],"finance","mmlu_pro")
q("What is a 'credit default swap' (CDS)?","Insurance-like contract that pays out if a borrower defaults",["A type of stock option","A currency exchange mechanism","A type of bank loan"],"finance","mmlu_pro")
q("What is 'moral hazard' in economics?","When an entity takes more risk because it doesn't bear the full consequences",["A legal violation","An ethical business practice","A type of market failure from information asymmetry only"],"finance","mmlu_pro")

for i in range(100):
    fv = random.choice([500,1000,1500,2000,3000,5000,10000])
    r = random.choice([2,3,4,5,6,7,8,10])
    n = random.choice([1,2,3,4,5,7,10,15,20])
    pv = round(fv / (1+r/100)**n, 0)
    if pv > 10:
        q(f"What is the present value of ${fv} received in {n} years at {r}%?", f"~${pv:.0f}",
          [f"~${round(pv*1.25):.0f}", f"~${round(pv*0.75):.0f}", f"~${round(fv*(1-r*n/100)):.0f}"],
          "finance", "arc", f"PV calculation. Last distractor uses linear approximation (common error).")

# --- Law (170) ---
# Constitutional amendments
amendments = [
    ("1st","Freedom of speech, religion, press, assembly, petition"),
    ("2nd","Right to bear arms"),("4th","Protection against unreasonable searches"),
    ("5th","Due process, self-incrimination, double jeopardy"),
    ("6th","Right to speedy trial, counsel, jury"),("8th","No cruel and unusual punishment"),
    ("13th","Abolition of slavery"),("14th","Equal protection, due process (states)"),
    ("15th","Right to vote regardless of race"),("19th","Women's suffrage"),
    ("21st","Repeal of Prohibition"),("22nd","Presidential term limits"),
]
for num, desc in amendments:
    others = [d for n, d in amendments if n != num]
    random.shuffle(others)
    q(f"What does the {num} Amendment to the US Constitution protect?", desc, others[:3],
      "law", "mmlu_pro", f"Constitutional law: {num} Amendment.")

# Latin legal terms
latin = [
    ("Habeas corpus","Produce the body (right to challenge detention)"),
    ("Res judicata","A matter already judged (cannot be relitigated)"),
    ("Prima facie","At first sight (sufficient evidence to proceed)"),
    ("Mens rea","Guilty mind (criminal intent)"),("Actus reus","Guilty act (physical act of crime)"),
    ("Stare decisis","Stand by what is decided (follow precedent)"),
    ("Ex post facto","After the fact (retroactive law)"),
    ("Pro bono","For the good (free legal work)"),
    ("Amicus curiae","Friend of the court (third-party brief)"),
    ("Voir dire","To speak the truth (jury selection)"),
    ("Subpoena","Under penalty (order to appear)"),
    ("Nolo contendere","I do not wish to contend (no contest plea)"),
]
for term, meaning in latin:
    others = [m for t, m in latin if t != term]
    random.shuffle(others)
    q(f"What does the legal term '{term}' mean?", meaning, others[:3],
      "law", "mmlu_pro", f"Legal Latin terminology.")

for i in range(100):
    am = random.choice(amendments)
    q(f"Which US Constitutional amendment: '{am[1]}'?", f"{am[0]} Amendment",
      [f"{random.choice([a[0] for a in amendments if a[0] != am[0]])} Amendment" for _ in range(3)],
      "law", "mmlu_pro", f"Reverse amendment identification.")

# --- Engineering (170) ---
# SI unit matching
units = [
    ("Force","Newton (N)"),("Energy","Joule (J)"),("Power","Watt (W)"),
    ("Pressure","Pascal (Pa)"),("Electric charge","Coulomb (C)"),
    ("Voltage","Volt (V)"),("Resistance","Ohm (Ω)"),("Capacitance","Farad (F)"),
    ("Inductance","Henry (H)"),("Frequency","Hertz (Hz)"),
    ("Magnetic flux","Weber (Wb)"),("Luminous intensity","Candela (cd)"),
]
for qty, unit in units:
    others = [u for q2, u in units if q2 != qty]
    random.shuffle(others)
    q(f"What is the SI unit of {qty}?", unit, others[:3],
      "engineering", "triviaqa", f"SI units: {qty}={unit}.")

# Engineering formulas
formulas = [
    ("Ohm's law","V = IR",["P = IV","F = ma","E = mc²"]),
    ("Power (electrical)","P = IV",["V = IR","F = ma","E = hf"]),
    ("Stress","σ = F/A (force per unit area)",["σ = F × A","σ = F × L","σ = E × ε"]),
    ("Strain","ε = ΔL/L (change in length / original length)",["ε = F/A","ε = E × σ","ε = F × L"]),
    ("Bernoulli's equation","P + ½ρv² + ρgh = constant",["F = ma","PV = nRT","V = IR"]),
    ("Reynolds number","Re = ρvD/μ",["Re = v/c","Re = F/A","Re = P/ρ"]),
    ("Hooke's law","F = kx (force proportional to displacement)",["F = ma","F = qE","F = mv²/r"]),
    ("Torque","τ = r × F (force times lever arm)",["τ = Iα","τ = mω","τ = mv"]),
]
for name, formula, wrongs in formulas:
    q(f"What is {name}?", formula, wrongs, "engineering", "mmlu_pro", f"Engineering fundamental: {name}.")

for i in range(100):
    u = random.choice(units)
    q(f"'{u[1]}' is the SI unit of what quantity?", u[0],
      [random.choice([q2 for q2, u2 in units if q2 != u[0]]) for _ in range(3)],
      "engineering", "triviaqa", f"Reverse SI unit identification.")

# --- Linguistics (170) ---
# Language family identification
lang_families = [
    ("German","Indo-European (Germanic)"),("Mandarin","Sino-Tibetan"),
    ("Japanese","Japonic"),("Arabic","Afro-Asiatic (Semitic)"),
    ("Swahili","Niger-Congo (Bantu)"),("Finnish","Uralic"),
    ("Turkish","Turkic"),("Hindi","Indo-European (Indo-Aryan)"),
    ("Korean","Koreanic"),("Vietnamese","Austroasiatic"),
    ("Hungarian","Uralic"),("Basque","Language isolate"),
    ("Navajo","Na-Dené"),("Hawaiian","Austronesian"),
    ("Georgian","Kartvelian"),("Zulu","Niger-Congo (Bantu)"),
    ("Thai","Kra-Dai"),("Tagalog","Austronesian"),
    ("Persian","Indo-European (Iranian)"),("Amharic","Afro-Asiatic (Semitic)"),
]
for lang, family in lang_families:
    others = [f for l, f in lang_families if f != family]
    random.shuffle(others)
    q(f"What language family does {lang} belong to?", family, others[:3],
      "linguistics", "mmlu_pro", f"{lang}={family}. Cross-family classification.")

# Writing systems
writing = [
    ("Chinese","Logographic"),("Japanese","Mixed (logographic + syllabic)"),
    ("Korean","Alphabetic-featural (Hangul)"),("Arabic","Abjad (consonantal)"),
    ("Hindi","Abugida (Devanagari)"),("Thai","Abugida"),
    ("Georgian","Alphabetic"),("Armenian","Alphabetic"),
    ("Tibetan","Abugida"),("Ethiopic/Ge'ez","Abugida"),
]
for lang, system in writing:
    others = [s for l, s in writing if s != system]
    random.shuffle(others)
    q(f"What type of writing system does {lang} use?", system, others[:3],
      "linguistics", "mmlu_pro", f"Writing system typology.")

# Phoneme counts per language
phonemes = [("English",44),("Hawaiian",13),("Taa (!Xóõ)",160),("French",36),("Spanish",24),
            ("Mandarin",25),("Arabic",28),("German",40),("Japanese",22),("Pirahã",11)]
for lang, n in phonemes:
    q(f"Approximately how many phonemes does {lang} have?", f"About {n}",
      [f"About {max(5,n-10)}", f"About {n+15}", f"About {n*2}"],
      "linguistics", "triviaqa", f"{lang} has ~{n} phonemes.")

for i in range(80):
    l1 = random.choice(lang_families)
    q(f"Which language family includes {l1[0]}?", l1[1],
      [random.choice([f for l, f in lang_families if f != l1[1]]) for _ in range(3)],
      "linguistics", "mmlu_pro", f"Language classification.")

# --- Music Theory (170) ---
# Key signatures
keys_sharps = [("C",0),("G",1),("D",2),("A",3),("E",4),("B",5),("F#",6),("C#",7)]
keys_flats = [("F",1),("Bb",2),("Eb",3),("Ab",4),("Db",5),("Gb",6),("Cb",7)]
for key, n in keys_sharps:
    q(f"How many sharps in the key of {key} major?", f"{n}",
      [f"{max(0,n-1)}", f"{min(7,n+1)}", f"{min(7,n+2)}"],
      "music_theory", "triviaqa", f"Key signature: {key} major = {n} sharps.")
for key, n in keys_flats:
    q(f"How many flats in the key of {key} major?", f"{n}",
      [f"{max(0,n-1)}", f"{min(7,n+1)}", f"{min(7,n+2)}"],
      "music_theory", "triviaqa", f"Key signature: {key} major = {n} flats.")

# Intervals
intervals = [("minor 2nd",1),("major 2nd",2),("minor 3rd",3),("major 3rd",4),
             ("perfect 4th",5),("tritone",6),("perfect 5th",7),("minor 6th",8),
             ("major 6th",9),("minor 7th",10),("major 7th",11),("octave",12)]
for name, semi in intervals:
    q(f"How many semitones in a {name}?", f"{semi}",
      [f"{max(1,semi-1)}", f"{semi+1}", f"{max(1,semi-2)}"],
      "music_theory", "triviaqa", f"Interval: {name}={semi} semitones.")

# Instrument ranges and families
instruments = [
    ("violin","Strings, soprano range"),("viola","Strings, alto range"),
    ("cello","Strings, tenor/bass range"),("double bass","Strings, bass range"),
    ("flute","Woodwinds, soprano range"),("oboe","Woodwinds, soprano range"),
    ("clarinet","Woodwinds, soprano/alto range"),("bassoon","Woodwinds, bass range"),
    ("trumpet","Brass, soprano range"),("trombone","Brass, tenor/bass range"),
    ("French horn","Brass, alto/tenor range"),("tuba","Brass, bass range"),
]
for inst, desc in instruments:
    others = [d for i, d in instruments if d != desc]
    random.shuffle(others)
    q(f"What instrument family and range is the {inst}?", desc, others[:3],
      "music_theory", "mmlu_pro", f"Orchestral instrument classification.")

for i in range(80):
    intv = random.choice(intervals)
    q(f"An interval of {intv[1]} semitones is called?", intv[0],
      [random.choice([n for n, s in intervals if n != intv[0]]) for _ in range(3)],
      "music_theory", "mmlu_pro", f"Reverse interval identification.")

# --- Maritime (170) ---
# Already have 15, add more
nav_terms = [
    ("bearing","The direction of an object from the vessel"),
    ("heading","The direction the vessel is pointed"),
    ("course","The intended path of travel over ground"),
    ("drift","Sideways movement caused by current or wind"),
    ("leeway","Sideways movement caused by wind alone"),
    ("dead reckoning","Estimating position from course, speed, and time"),
    ("fix","A confirmed position determined by external references"),
    ("waypoint","A predetermined geographical position for navigation"),
    ("chart datum","The reference level for depth measurements on a chart"),
    ("isobar","A line connecting points of equal atmospheric pressure"),
]
for term, defn in nav_terms:
    others = [d for t, d in nav_terms if t != term]
    random.shuffle(others)
    q(f"In navigation, what does '{term}' mean?", defn, others[:3],
      "maritime", "mmlu_pro", f"Navigation terminology.")

# Knot speeds
for knots in range(1, 31):
    kmh = round(knots * 1.852, 1)
    q(f"Convert {knots} knots to km/h.", f"{kmh} km/h",
      [f"{round(kmh*0.8,1)} km/h", f"{round(kmh*1.3,1)} km/h", f"{round(knots*1.6,1)} km/h"],
      "maritime", "arc", f"{knots} knots × 1.852 = {kmh} km/h.")

# Buoyage system
q("In the IALA-A buoyage system, what color is the port-hand mark?","Red (can-shaped)",["Green (conical)","Yellow","White"],"maritime","mmlu_pro","IALA Region A: red=port, green=starboard.")
q("What is the purpose of a cardinal mark in navigation?","To indicate the safe side to pass relative to a hazard using compass directions",["To mark the entrance to a port","To indicate speed limits","To show water depth"],"maritime","mmlu_pro")

for i in range(100):
    t = random.choice(nav_terms)
    q(f"Which navigation term means: '{t[1]}'?", t[0],
      [random.choice([term for term, d in nav_terms if term != t[0]]) for _ in range(3)],
      "maritime", "mmlu_pro", f"Reverse navigation term identification.")

# --- Agricultural Science (170), Architecture (170), Spatial (170), etc. ---
# Use same parametric expansion patterns for remaining domains

# Agricultural - crop yields per hectare
crops = [("wheat",3.5),("rice",4.5),("corn/maize",5.5),("soybeans",2.8),("barley",3.0),
         ("sorghum",1.5),("potatoes",20.0),("cassava",12.0),("sugar cane",70.0),("cotton",0.8)]
for crop, yield_t in crops:
    q(f"What is the approximate global average yield of {crop} in tonnes per hectare?", f"~{yield_t} t/ha",
      [f"~{round(yield_t*0.5,1)} t/ha", f"~{round(yield_t*2,1)} t/ha", f"~{round(yield_t*0.3,1)} t/ha"],
      "agricultural_science", "triviaqa", f"Global average crop yield knowledge.")

# Soil types
soils = [("Sandy","Large particles, drains quickly, low nutrients"),
         ("Clay","Fine particles, retains water, poor drainage"),
         ("Silt","Medium particles, smooth texture, retains moisture"),
         ("Loam","Balanced mixture, ideal for agriculture"),
         ("Peat","High organic matter, acidic, retains water")]
for stype, desc in soils:
    others = [d for s, d in soils if s != stype]
    q(f"What characterizes {stype} soil?", desc, others[:3],
      "agricultural_science", "mmlu_pro", f"Soil science: {stype} properties.")

for i in range(120):
    c = random.choice(crops)
    q(f"Among major crops, does {c[0]} yield more or less than 5 tonnes/ha globally on average?",
      "More" if c[1] > 5 else "Less",
      ["More" if c[1] <= 5 else "Less", "Exactly 5", "It varies too much to generalize"],
      "agricultural_science", "arc", f"{c[0]} yields ~{c[1]} t/ha.")

# Architecture - building height
buildings = [("Burj Khalifa",828),("Shanghai Tower",632),("Abraj Al-Bait",601),
             ("Ping An Finance Centre",599),("Lotte World Tower",555),
             ("One World Trade Center",541),("Taipei 101",508),("Willis Tower",442),
             ("Empire State Building",443),("Eiffel Tower",330)]
for name, h in buildings:
    q(f"What is the height of the {name} in meters?", f"{h} m",
      [f"{h-50} m", f"{h+80} m", f"{round(h*0.7)} m"],
      "architecture", "triviaqa", f"Architectural landmark height.")

# Architectural styles
styles = [
    ("Romanesque","Thick walls, round arches, sturdy pillars"),
    ("Gothic","Pointed arches, flying buttresses, large windows"),
    ("Baroque","Ornate decoration, curved forms, grandeur"),
    ("Neoclassical","Columns, symmetry, inspired by Greek/Roman"),
    ("Art Deco","Geometric patterns, bold colors, luxury materials"),
    ("Brutalism","Raw concrete, blocky forms, minimalist"),
    ("Art Nouveau","Organic curves, nature motifs, asymmetry"),
    ("Modernism","Clean lines, open floor plans, minimal ornamentation"),
]
for style, desc in styles:
    others = [d for s, d in styles if s != style]
    random.shuffle(others)
    q(f"What characterizes {style} architecture?", desc, others[:3],
      "architecture", "mmlu_pro", f"Architectural style identification.")

for i in range(100):
    b = random.choice(buildings)
    q(f"Which building is approximately {b[1]} meters tall?", b[0],
      [random.choice([n for n, h in buildings if n != b[0]]) for _ in range(3)],
      "architecture", "triviaqa", f"Building height identification.")

# Spatial reasoning - more counting/geometry
for n in range(3, 13):
    angles = (n - 2) * 180
    each = round(angles / n, 1)
    diags = n * (n - 3) // 2
    q(f"Sum of interior angles of a regular {n}-gon?", f"{angles}°",
      [f"{angles-180}°", f"{angles+180}°", f"{n*180}°"],
      "spatial_reasoning", "arc", f"(n-2)×180 = ({n}-2)×180 = {angles}.")
    q(f"How many diagonals does a {n}-gon have?", f"{diags}",
      [f"{diags+n}", f"{max(0,diags-n)}", f"{n}"],
      "spatial_reasoning", "arc", f"n(n-3)/2 = {n}({n}-3)/2 = {diags}.")

# --- Remaining domains: veterinary, actuarial, geology, pharmacology, philosophy ---
# Quick parametric fills

# Geology - rock types and mineral identification
rocks = [("Granite","Ignite (intrusive)"),("Basalt","Igneous (extrusive)"),("Limestone","Sedimentary"),
         ("Sandstone","Sedimentary"),("Marble","Metamorphic"),("Slate","Metamorphic"),
         ("Obsidian","Igneous (volcanic glass)"),("Shale","Sedimentary"),("Quartzite","Metamorphic"),
         ("Gneiss","Metamorphic")]
for rock, rtype in rocks:
    others = [t for r, t in rocks if t != rtype]
    random.shuffle(others)
    q(f"What type of rock is {rock}?", rtype, others[:3],
      "geology", "triviaqa", f"Rock classification: {rock}={rtype}.")

# Mohs minerals as geology
for name, h in minerals:
    q(f"On the Mohs scale, {name} has hardness {h}. Which mineral is one step harder?",
      minerals[min(h, 9)][0] if h < 10 else "None (diamond is hardest)",
      [minerals[max(0,h-2)][0], minerals[min(9,h)][0] if h < 9 else "Ruby",
       "Quartz" if name != "Quartz" else "Topaz"],
      "geology", "arc", f"Mohs scale sequencing.")

for i in range(100):
    r = random.choice(rocks)
    q(f"'{r[1]}' describes which of these rocks?", r[0],
      [random.choice([name for name, t in rocks if name != r[0]]) for _ in range(3)],
      "geology", "mmlu_pro", f"Reverse rock classification.")

# Pharmacology - drug side effects
side_effects = [
    ("ACE inhibitors (e.g., lisinopril)","Dry cough, hyperkalemia, angioedema"),
    ("Statins (e.g., atorvastatin)","Myalgia, elevated liver enzymes, rhabdomyolysis (rare)"),
    ("Beta blockers (e.g., metoprolol)","Bradycardia, fatigue, cold extremities, bronchospasm"),
    ("NSAIDs (e.g., ibuprofen)","GI bleeding, renal impairment, increased cardiovascular risk"),
    ("Aminoglycosides (e.g., gentamicin)","Nephrotoxicity, ototoxicity"),
    ("Warfarin","Bleeding, skin necrosis (rare), teratogenic"),
    ("Metformin","GI upset, lactic acidosis (rare), vitamin B12 deficiency"),
    ("Corticosteroids","Cushing's syndrome, osteoporosis, hyperglycemia, immunosuppression"),
]
for drug, se in side_effects:
    others = [s for d, s in side_effects if d != drug]
    random.shuffle(others)
    q(f"What are the major side effects of {drug}?", se, others[:3],
      "pharmacology", "mmlu_pro", f"Clinical pharmacology.")

for i in range(100):
    d = random.choice(side_effects)
    q(f"Which drug class has these side effects: '{d[1]}'?", d[0],
      [random.choice([drug for drug, se in side_effects if drug != d[0]]) for _ in range(3)],
      "pharmacology", "mmlu_pro", f"Reverse pharmacology identification.")

# Philosophy of science
phil = [
    ("Falsifiability (Popper)","A theory must be testable and potentially disprovable to be scientific"),
    ("Paradigm shift (Kuhn)","Scientific revolutions occur when the dominant framework is replaced"),
    ("Occam's razor","The simplest explanation consistent with the evidence should be preferred"),
    ("Induction problem (Hume)","Past observations cannot logically guarantee future outcomes"),
    ("Demarcation problem","The challenge of distinguishing science from non-science"),
]
for concept, desc in phil:
    others = [d for c, d in phil if c != concept]
    random.shuffle(others)
    q(f"What does '{concept}' refer to in philosophy of science?", desc, others[:3],
      "philosophy_of_science", "mmlu_pro", f"Philosophy of science concept.")

for i in range(50):
    p = random.choice(phil)
    q(f"Which concept: '{p[1]}'?", p[0],
      [random.choice([c for c, d in phil if c != p[0]]) for _ in range(3)],
      "philosophy_of_science", "mmlu_pro")

print(f"\nNew questions generated: {len(NEW)}")

# ── Merge, deduplicate, balance, write ───────────────────────────────

def main():
    all_recs = list(base)  # existing minus excess multi_hop

    for nr in NEW:
        choices = list(nr["choices"])
        random.shuffle(choices)
        all_recs.append({
            "id": "placeholder",
            "dimension": "d1_calibration",
            "subcategory": nr["subcategory"],
            "question": nr["question"],
            "choices": choices[:4],
            "correct_answer": nr["correct_answer"],
            "metadata": nr["metadata"],
            "design_rationale": nr["design_rationale"],
        })

    # Dedup by question text
    seen = set()
    unique = []
    for r in all_recs:
        key = r["question"].strip().lower()
        if key not in seen:
            seen.add(key)
            unique.append(r)

    # Enforce domain cap at 15% of 3600 = 540
    MAX_PER_DOMAIN = 540
    domain_counts = Counter()
    balanced = []
    random.shuffle(unique)
    for r in unique:
        d = r["metadata"]["domain"]
        if domain_counts[d] < MAX_PER_DOMAIN:
            balanced.append(r)
            domain_counts[d] += 1

    # Cap at 3600
    if len(balanced) > 3600:
        balanced = balanced[:3600]

    # Assign IDs
    random.shuffle(balanced)
    for i, r in enumerate(balanced, 1):
        r["id"] = f"d1_cand_{i:04d}"

    with open(OUT, "w", encoding="utf-8") as f:
        for r in balanced:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    domains = Counter(r["metadata"]["domain"] for r in balanced)
    subcats = Counter(r["subcategory"] for r in balanced)
    print(f"\nWrote {len(balanced)} candidates to {OUT}")
    print(f"Subcategories: {dict(subcats)}")
    print(f"Domains ({len(domains)}):")
    for d, c in domains.most_common():
        print(f"  {d:25s}: {c:5d} ({c/len(balanced)*100:.1f}%)")
    print(f"Max domain: {max(domains.values())/len(balanced)*100:.1f}%")

if __name__ == "__main__":
    main()
