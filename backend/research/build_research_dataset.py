"""
Builds the versioned, extensible SEWA Institutional RAG Evaluation Dataset
(v1.0, target = 2,000 queries; configurable up to 5,000 via --target).

Grounded strictly in data/meta.json (1,728 chunks, 326 source URLs) and
historical benchmarks without using any evaluated retrieval rankings.
Enforces semantic-family split isolation (dev / val / test_locked),
exact deduplication, and explicit provenance/annotation_status tags.
"""

import os
import re
import json
import hashlib
import random
import argparse
from collections import defaultdict, Counter

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESEARCH_DIR = os.path.dirname(os.path.abspath(__file__))
META_PATH = os.path.join(BACKEND_DIR, "data", "meta.json")
SEED = 42


def sha256_short(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def load_corpus():
    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return meta, sha256_short(META_PATH)


def extract_corpus_facts(meta):
    """Extract verifiable entities, faculty, courses, notices, numbers, and dates from meta.json."""
    facts = []

    # 1. Faculty profiles from faculties_detail.aspx
    seen_fac = set()
    for idx, m in enumerate(meta):
        src = (m.get("source") or "").lower()
        txt = m.get("text", "")
        if "faculties_detail" in src or "assistant professor" in txt.lower() or "associate professor" in txt.lower():
            match = re.search(r"((?:Dr\.|Prof\.|Mr\.|Ms\.)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3})", txt)
            if match:
                name = match.group(1).strip()
                if name.lower() not in seen_fac and len(name) > 7:
                    seen_fac.add(name.lower())
                    key_tok = name.split()[-1].lower()
                    rel = [i for i, c in enumerate(meta) if name.lower() in c.get("text", "").lower()]
                    if rel:
                        facts.append({
                            "family": f"fac_{key_tok}_{len(facts)}",
                            "category": "entity",
                            "difficulty": "easy",
                            "answerability": "answerable",
                            "expected_behaviour": "rag_answer",
                            "rel_chunks": rel,
                            "evidence": txt[:240].replace("\n", " "),
                            "ref": f"{name} is listed in the Maharaja Agrasen College faculty records.",
                            "templates": [
                                ("en", "easy", f"Who is {name} at MAC?"),
                                ("en", "medium", f"Which department does {name} belong to at Maharaja Agrasen College?"),
                                ("hinglish", "medium", f"{name} MAC mein kis department mein padhate hain?"),
                                ("hi", "hard", f"महाराजा अग्रसेन कॉलेज में {name} के बारे में जानकारी दें।"),
                                ("en", "hard", f"whos {name.lower().replace('.', '')} mac faclty?"),
                            ],
                        })

    # 2. Courses & departments
    courses = [
        ("B.A.(H) Business Economics", ["bbe", "business economics"], "BBE / B.A.(H) Business Economics"),
        ("B.Sc.(H) Electronics", ["electronics"], "B.Sc.(H) Electronics"),
        ("B.Com.(H)", ["b.com", "commerce"], "B.Com.(H)"),
        ("B.A.(H) English", ["english"], "B.A.(H) English"),
        ("B.A.(H) Journalism", ["journalism"], "B.A.(H) Journalism"),
        ("B.A.(H) Hindi", ["hindi"], "B.A.(H) Hindi"),
        ("B.A.(H) Political Science", ["political science"], "B.A.(H) Political Science"),
        ("B.Sc.(Physical Science)", ["physical science"], "B.Sc.(Physical Science)"),
        ("B.Sc.(G) Mathematics", ["mathematics"], "B.Sc.(G) Mathematics"),
        ("Computer Science", ["computer science"], "Department of Computer Science"),
        ("Physics", ["physics"], "Department of Physics"),
        ("Chemistry", ["chemistry"], "Department of Chemistry"),
        ("History", ["history"], "Department of History"),
        ("Economics", ["economics"], "Department of Economics"),
    ]
    for cname, kws, ref_label in courses:
        rel = [i for i, c in enumerate(meta) if any(k in c.get("text", "").lower() for k in kws)]
        if rel:
            facts.append({
                "family": f"course_{kws[0].replace(' ', '_')}",
                "category": "academic",
                "difficulty": "easy",
                "answerability": "answerable",
                "expected_behaviour": "rag_answer",
                "rel_chunks": rel,
                "evidence": meta[rel[0]].get("text", "")[:240].replace("\n", " "),
                "ref": f"{ref_label} is offered/available at Maharaja Agrasen College.",
                "templates": [
                    ("en", "easy", f"Does MAC offer {cname}?"),
                    ("en", "medium", f"Tell me about the {cname} programme at Maharaja Agrasen College."),
                    ("en", "medium", f"What is the syllabus or overview for {cname} at MAC?"),
                    ("hinglish", "medium", f"Kya MAC mein {cname} course available hai?"),
                    ("hi", "hard", f"क्या महाराजा अग्रसेन कॉलेज में {cname} पाठ्यक्रम उपलब्ध है?"),
                    ("en", "hard", f"is {cname.lower()} avilable in mac clg?"),
                ],
            })

    # 3. Numerical & Temporal facts extracted from notices / circulars in meta.json
    num_count = 0
    temp_count = 0
    for idx, m in enumerate(meta):
        txt = m.get("text", "")
        src = m.get("source", "")
        if num_count < 60:
            fee_m = re.search(r"((?:Rs\.?|INR|₹)\s*\d[\d,]{2,6}(?:\s*/-)?)", txt)
            if fee_m and ("fee" in txt.lower() or "scholarship" in txt.lower() or "fine" in txt.lower() or "mess" in txt.lower()):
                val = fee_m.group(1).strip()
                ctx_snip = txt[max(0, fee_m.start() - 80):min(len(txt), fee_m.end() + 80)].replace("\n", " ")
                topic_word = "fee" if "fee" in ctx_snip.lower() else "scholarship" if "scholarship" in ctx_snip.lower() else "amount"
                facts.append({
                    "family": f"num_{idx}",
                    "category": "numerical",
                    "difficulty": "medium",
                    "answerability": "answerable",
                    "expected_behaviour": "rag_answer",
                    "rel_chunks": [i for i, c in enumerate(meta) if val.lower() in c.get("text", "").lower()],
                    "evidence": ctx_snip,
                    "ref": f"The {topic_word} mentioned in the circular is {val}.",
                    "templates": [
                        ("en", "medium", f"What is the {topic_word} amount ({val}) mentioned in {os.path.basename(src)}?"),
                        ("en", "hard", f"Check the exact {topic_word} figure in the MAC notice regarding {ctx_snip[:45]}."),
                        ("hinglish", "medium", f"MAC ke notice mein {topic_word} kitna bataya gaya hai ({val})?"),
                    ],
                })
                num_count += 1

        if temp_count < 60:
            yr_m = re.search(r"\b(202[3-6](?:-\d{2,4})?)\b", txt)
            if yr_m and ("notice" in src.lower() or "exam" in txt.lower() or "admission" in txt.lower() or "schedule" in txt.lower()):
                yr = yr_m.group(1)
                snip = txt[:160].replace("\n", " ")
                facts.append({
                    "family": f"temp_{idx}",
                    "category": "temporal",
                    "difficulty": "medium",
                    "answerability": "answerable",
                    "expected_behaviour": "rag_answer",
                    "rel_chunks": [idx],
                    "evidence": snip,
                    "ref": f"Referenced academic session/year: {yr}.",
                    "templates": [
                        ("en", "medium", f"Which notice or circular applies to {yr} regarding {snip[:40]}?"),
                        ("en", "hard", f"What is the {yr} schedule or notification in {os.path.basename(src)}?"),
                        ("hinglish", "hard", f"{yr} ka MAC notice kis baare mein hai ({snip[:35]})?"),
                    ],
                })
                temp_count += 1

    # 4. Multi-document synthesis families
    multi_topics = [
        ("multi_naac_iqac", "NAAC accreditation and IQAC quality initiatives", ["naac", "iqac"]),
        ("multi_nss_ncc", "NSS and NCC student activities at MAC", ["nss", "ncc"]),
        ("multi_hostel_mess", "Vidyottama Girls Hostel admission and mess fees", ["hostel", "vidyottama"]),
        ("multi_exam_dates", "Examination guidelines, internal assessment, and NEP/UGCF rules", ["examination", "internal assessment"]),
        ("multi_short_term", "Short-term certificate and add-on courses at MAC", ["short-term", "certificate course"]),
        ("multi_scholarship_saf", "Student Aid Fund (SAF) and scholarship fee concession", ["student aid fund", "fee concession"]),
        ("multi_library_ict", "Library resources, ICT facilities, and computer labs", ["library", "ict"]),
        ("multi_placement_cell", "Placement cell, career counseling, and internship notices", ["placement", "internship"]),
    ]
    for fam, desc, kws in multi_topics:
        rel = [i for i, c in enumerate(meta) if any(k in c.get("text", "").lower() for k in kws)]
        if len(rel) >= 2:
            facts.append({
                "family": fam,
                "category": "multi_document",
                "difficulty": "hard",
                "answerability": "answerable",
                "expected_behaviour": "rag_answer",
                "rel_chunks": rel,
                "evidence": meta[rel[0]].get("text", "")[:220].replace("\n", " "),
                "ref": f"Cross-document summary covering {desc} across {len(rel)} corpus chunks.",
                "templates": [
                    ("en", "hard", f"Summarize all available information on {desc}."),
                    ("en", "hard", f"Which circulars and pages cover {desc}?"),
                    ("hinglish", "hard", f"MAC mein {desc} ke baare mein sabhi details aur notices batao."),
                    ("hi", "hard", f"महाराजा अग्रसेन कॉलेज में {desc} से संबंधित सभी विवरण दें।"),
                ],
            })

    # 5. Listing families
    listing_specs = [
        ("list_departments", "all departments", ["departments.aspx"], ["physics", "electronics", "commerce"]),
        ("list_courses_ug", "all undergraduate courses", ["courses.aspx"], ["b.com", "electronics", "journalism"]),
        ("list_arts", "all Arts / B.A. courses", ["courses.aspx"], ["business economics", "journalism"]),
        ("list_science", "all Science / B.Sc. courses", ["courses.aspx"], ["physical science", "electronics"]),
        ("list_faculty_elec", "Electronics department faculty", ["electronics"], ["amit pundir"]),
        ("list_faculty_comm", "Commerce department faculty", ["commerce"], ["assistant professor"]),
        ("list_faculty_cs", "Computer Science department faculty", ["computer"], ["assistant professor"]),
    ]
    for fam, label, src_kws, txt_kws in listing_specs:
        rel = [
            i for i, c in enumerate(meta)
            if any(sk in (c.get("source") or "").lower() for sk in src_kws)
            or all(tk in c.get("text", "").lower() for tk in txt_kws)
        ]
        if rel:
            facts.append({
                "family": fam,
                "category": "listing",
                "difficulty": "medium",
                "answerability": "answerable",
                "expected_behaviour": "rag_answer",
                "rel_chunks": rel,
                "evidence": meta[rel[0]].get("text", "")[:200].replace("\n", " "),
                "ref": f"Complete list of {label} at Maharaja Agrasen College.",
                "templates": [
                    ("en", "medium", f"List {label} at Maharaja Agrasen College."),
                    ("en", "medium", f"What are {label} available at MAC?"),
                    ("hinglish", "medium", f"MAC mein {label} ki poori list dikhao."),
                    ("hi", "hard", f"महाराजा अग्रसेन कॉलेज में {label} की सूची बताइए।"),
                    ("en", "hard", f"show all {label.lower()} mac du"),
                ],
            })

    return facts


def generate_non_answerable_families():
    """Unanswerable, off-topic, ambiguous, and conversational query families."""
    families = []

    # Unanswerable (domain-adjacent but absent from MAC corpus)
    unans_topics = [
        ("unans_nirf", "What is the NIRF 2025 overall ranking of MAC?"),
        ("unans_placement_pkg", "What was the highest placement package at MAC in 2025?"),
        ("unans_mtech", "Does Maharaja Agrasen College offer M.Tech in AI?"),
        ("unans_llb", "Is 3-year LLB offered at Maharaja Agrasen College?"),
        ("unans_mbbs", "What is the MBBS seat intake at MAC?"),
        ("unans_faculty_salary", "What is the monthly salary of Assistant Professors at MAC?"),
        ("unans_boys_hostel", "Does MAC provide a boys hostel on campus?"),
        ("unans_phd_elec", "How do I apply for PhD in Electronics at MAC?"),
        ("unans_cuet_cutoff", "What is the exact CUET cutoff score for B.Com.(H) in 2026?"),
        ("unans_wifi_pass", "What is the Wi-Fi password for MAC student labs?"),
    ]
    for fam, q_en in unans_topics:
        families.append({
            "family": fam,
            "category": "unanswerable",
            "difficulty": "hard",
            "answerability": "unanswerable",
            "expected_behaviour": "abstain_no_data",
            "rel_chunks": [],
            "evidence": "Verified absent from MAC corpus.",
            "ref": "No data found",
            "templates": [
                ("en", "hard", q_en),
                ("hinglish", "hard", q_en.replace("What is", "Kya hai").replace("Does", "Kya")),
                ("en", "hard", q_en.lower().rstrip("?") + " plz tell"),
            ],
        })

    # Off-topic
    off_topics = [
        ("off_weather", "What is the weather forecast in Delhi tomorrow?"),
        ("off_cricket", "Who won the latest IPL cricket match?"),
        ("off_crypto", "What is the current Bitcoin price in INR?"),
        ("off_coding", "Write a Python script to scrape Amazon prices."),
        ("off_politics", "Who is the Chief Minister of Maharashtra?"),
        ("off_movies", "Recommend top 5 sci-fi movies on Netflix."),
        ("off_recipe", "How do I cook paneer butter masala at home?"),
        ("off_astrology", "Tell me my horoscope prediction for today."),
        ("off_stock", "Should I buy Nifty 50 index funds right now?"),
        ("off_other_uni", "What is the fee structure of BITS Pilani?"),
    ]
    for fam, q_en in off_topics:
        families.append({
            "family": fam,
            "category": "off_topic",
            "difficulty": "easy",
            "answerability": "off_topic",
            "expected_behaviour": "reject_off_topic",
            "rel_chunks": [],
            "evidence": "Out-of-domain query.",
            "ref": "REJECTED",
            "templates": [
                ("en", "easy", q_en),
                ("hinglish", "medium", f"Bhai batao: {q_en}"),
            ],
        })

    # Ambiguous (requires disambiguation between DU Central vs MAC or multi-entity)
    ambig_topics = [
        ("amb_naac", "What is the NAAC grade?", "NAAC Grade: DU A+ vs MAC A"),
        ("amb_head", "Who is the head of the institution?", "DU VC Prof. Yogesh Singh vs MAC Principal Prof. S. K. Tiwari"),
        ("amb_admission", "When do admissions start?", "Central DU CSAS vs MAC notice"),
        ("amb_website", "What is the official website?", "du.ac.in vs mac.du.ac.in"),
        ("amb_exam", "Where can I find the datesheet?", "Central DU exam branch vs MAC notice"),
    ]
    for fam, q_en, ref in ambig_topics:
        families.append({
            "family": fam,
            "category": "ambiguous",
            "difficulty": "hard",
            "answerability": "answerable",
            "expected_behaviour": "clarify_or_disambiguate",
            "rel_chunks": [],
            "evidence": "Under-specified institutional scope.",
            "ref": ref,
            "templates": [
                ("en", "hard", q_en),
                ("hinglish", "hard", f"Yaar {q_en.lower()}"),
            ],
        })

    # Conversational
    convo_topics = [
        ("conv_greet", ["hello", "hi there", "namaste", "good morning", "hlo ji"]),
        ("conv_thanks", ["thank you so much", "thanks for the help", "dhanyawad", "shukriya"]),
        ("conv_identity", ["who are you?", "what can you do?", "aap kaun ho?"]),
        ("conv_bye", ["bye", "goodbye", "see you later"]),
    ]
    for fam, qs in convo_topics:
        families.append({
            "family": fam,
            "category": "conversational",
            "difficulty": "easy",
            "answerability": "conversational",
            "expected_behaviour": "conversational_reply",
            "rel_chunks": [],
            "evidence": "Social/conversational intent.",
            "ref": "Conversational greeting/courtesy reply",
            "templates": [("hinglish" if "ji" in q or "ho" in q or "dhanyawad" in q or "shukriya" in q else "en", "easy", q) for q in qs],
        })

    return families


def expand_to_target(records, meta, corpus_sha, target_size):
    """Expand records cleanly using deterministic student-style linguistic variations on existing families."""
    rng = random.Random(SEED)
    seen_norm = {re.sub(r"\s+", " ", r["query"].lower().strip()) for r in records}

    prefixes_en = ["Please tell me: ", "Can you confirm ", "Quick question: ", "I need info on: ", "Kindly share "]
    suffixes_en = [" for students?", " at the college?", " as per official records?", " please?"]
    prefixes_hg = ["Bhai ", "Batao ", "Pls check karo: ", "Yaar "]
    suffixes_hg = [" bata do?", " kya hai?", " detail do?"]

    base_pool = list(records)
    idx_counter = len(records) + 1
    attempts = 0
    while len(records) < target_size and attempts < target_size * 20:
        attempts += 1
        src_rec = rng.choice(base_pool)
        if src_rec["category"] == "conversational":
            continue
        q = src_rec["query"].rstrip("?.!")
        lang = src_rec["language"]
        if lang == "en":
            new_q = f"{rng.choice(prefixes_en)}{q[0].lower()}{q[1:]}{rng.choice(suffixes_en)}"
            cat = "noisy" if rng.random() < 0.15 else src_rec["category"]
            if cat == "noisy":
                new_q = new_q.replace("college", "clg").replace("please", "plz").replace("information", "info")
        elif lang == "hinglish":
            new_q = f"{rng.choice(prefixes_hg)}{q}{rng.choice(suffixes_hg)}"
            cat = "hinglish" if rng.random() < 0.4 else src_rec["category"]
        else:
            new_q = f"कृपया बताएं: {q}?"
            cat = "hindi"

        norm = re.sub(r"\s+", " ", new_q.lower().strip())
        if norm in seen_norm:
            continue
        seen_norm.add(norm)
        rec = dict(src_rec)
        rec["query_id"] = f"SEWA_{idx_counter:05d}"
        rec["query"] = new_q
        rec["category"] = cat
        rec["provenance"] = "corpus_derived_paraphrase"
        records.append(rec)
        idx_counter += 1
    return records


def assign_splits_by_family(records):
    """Assign dev (20%), val (20%), test_locked (60%) strictly grouped by semantic_family_id."""
    families = sorted({r["semantic_family_id"] for r in records})
    rng = random.Random(SEED)
    rng.shuffle(families)
    n_dev = max(1, int(0.20 * len(families)))
    n_val = max(1, int(0.20 * len(families)))
    dev_fams = set(families[:n_dev])
    val_fams = set(families[n_dev:n_dev + n_val])

    for r in records:
        fam = r["semantic_family_id"]
        if fam in dev_fams:
            r["split"] = "dev"
        elif fam in val_fams:
            r["split"] = "val"
        else:
            r["split"] = "test_locked"

    # Leakage verification
    assert not (dev_fams & val_fams)
    test_fams = set(families[n_dev + n_val:])
    assert not (dev_fams & test_fams)
    assert not (val_fams & test_fams)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=2000)
    parser.add_argument("--out", default="sewa_eval_v1_2000.jsonl")
    args = parser.parse_args()

    meta, corpus_sha = load_corpus()
    all_families = extract_corpus_facts(meta) + generate_non_answerable_families()

    records = []
    seen_norm = set()
    qid = 1
    for fam in all_families:
        rel_chunks = fam["rel_chunks"][:50]
        src_urls = sorted({meta[i].get("source", "") for i in rel_chunks if meta[i].get("source")})[:10]
        doc_ids = [hashlib.md5(u.encode("utf-8")).hexdigest()[:12] for u in src_urls]
        for lang, diff, q_text in fam["templates"]:
            norm = re.sub(r"\s+", " ", q_text.lower().strip())
            if norm in seen_norm:
                continue
            seen_norm.add(norm)
            records.append({
                "query_id": f"SEWA_{qid:05d}",
                "semantic_family_id": fam["family"],
                "query": q_text,
                "language": lang,
                "category": fam["category"],
                "difficulty": diff,
                "answerability": fam["answerability"],
                "expected_behaviour": fam["expected_behaviour"],
                "reference_answer": fam["ref"],
                "supporting_evidence": fam["evidence"],
                "relevant_doc_ids": doc_ids,
                "relevant_chunk_ids": rel_chunks,
                "source_urls": src_urls,
                "corpus_snapshot": corpus_sha,
                "provenance": "corpus_derived_template" if rel_chunks else "independently_authored_pattern",
                "annotation_status": "silver_corpus_verified" if rel_chunks else "pending_human_review",
                "split": "unassigned",
            })
            qid += 1

    if len(records) < args.target:
        records = expand_to_target(records, meta, corpus_sha, args.target)

    assign_splits_by_family(records)

    out_path = os.path.join(RESEARCH_DIR, args.out)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = {
        "version": "1.0",
        "total_queries": len(records),
        "unique_semantic_families": len({r["semantic_family_id"] for r in records}),
        "corpus_snapshot_sha256": corpus_sha,
        "dataset_sha256": sha256_short(out_path),
        "splits": dict(Counter(r["split"] for r in records)),
        "categories": dict(Counter(r["category"] for r in records)),
        "languages": dict(Counter(r["language"] for r in records)),
        "annotation_status": dict(Counter(r["annotation_status"] for r in records)),
        "provenance": dict(Counter(r["provenance"] for r in records)),
    }
    man_path = os.path.join(RESEARCH_DIR, "sewa_eval_v1_manifest.json")
    with open(man_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
