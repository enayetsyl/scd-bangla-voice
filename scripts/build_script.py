"""Build the recording script: clean Bangla sentences from our books and stories.

Reads the folders/files listed in config/sources.json (.md, .txt, .docx),
keeps only clean Bangla prose sentences, picks a set that covers as many
Bangla sounds and letter clusters as possible, and splits it into sessions.

Usage:
    python scripts/build_script.py [--target 1600] [--per-session 100]

Output (git-ignored, it contains book text):
    data/script/all_sentences.jsonl   every usable sentence found
    data/script/selected.jsonl        the chosen set
    data/script/session_XX.json       one file per recording session
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "script"

BN = re.compile(r"[ঀ-৿]")
LATIN = re.compile(r"[A-Za-z]")
ARABIC = re.compile(r"[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]")
DIGIT = re.compile(r"[0-9০-৯]")
# Editorial / file-note words that are not book text.
BLOCK = re.compile(
    r"ফাইল|সংস্করণ|অফসেট|ফোলিও|ছাপা|পৃষ্ঠা|উৎস|প্রমাণ|স্পট|মিলকরণ|অনুশীলনী|"
    r"প্রশ্ন তৈরি|খালি জায়গা|শূন্যস্থান|সঠিক উত্তর|টিক চিহ্ন|নিচের|ছবি দেখ|ছবিতে|"
    r"আয়াত|সূরা|হাদিস|হাদীস|দোয়া|দু'আ|দুআ|কুরআন|কোরআন|"
    r"বাক্যে|বানান|কমা|পাঠের সঙ্গে|পাঠের সাথে|লেখা আছে|লেখা নেই|সংশোধন|বইয়ে|বইয়ের পাঠ|পাতার|অনুচ্ছেদের শুরু|ফাঁক|পাঠযোগ্য|ব্যবহারযোগ্য|সর্বত্র|ছাপে|ছাপা|শিরোনাম|পাঠ-পরিচিতি|৳|°|--|ৰ|ৱ"
)
# Characters F5 / IndicF5 cannot use, or that a reader cannot speak.
STRIP_MD = [
    (re.compile(r"^\s{0,3}>+\s?"), ""),
    (re.compile(r"\*\*|__|\*|`|~~"), ""),
    (re.compile(r"\[(.*?)\]\(.*?\)"), r"\1"),
    (re.compile(r"\((?:পৃষ্ঠা|পৃ\.)[^)]*\)"), ""),
]
SENT_SPLIT = re.compile(r"(?<=[।?!])\s+")
ALLOWED_END = ("।", "?", "!")
DASHES = re.compile(r"\s*[–—]\s*")


def read_text(path: Path) -> str:
    if path.suffix.lower() == ".docx":
        import docx  # python-docx

        # blank line between Word paragraphs: a title never merges into the next sentence
        return "\n\n".join(p.text for p in docx.Document(str(path)).paragraphs)
    return path.read_text(encoding="utf-8", errors="ignore")


def source_files(entry):
    p = Path(entry["path"])
    if p.is_file():
        yield p
        return
    pats = entry.get("glob", ["**/*.md", "**/*.txt", "**/*.docx"])
    for pat in pats:
        for f in sorted(p.glob(pat)):
            if f.name.startswith("~$"):
                continue
            yield f


def clean_line(line: str):
    s = line.strip()
    if not s or s.startswith(("#", "|", "---", "```", "<", "!")):
        return None
    if re.fullmatch(r"\*?\(.*\)\*?", s):  # *(picture notes)*
        return None
    for pat, rep in STRIP_MD:
        s = pat.sub(rep, s)
    s = re.sub(r"^\s*([-*•]|[০-৯0-9]+[.)।])\s+", "", s)  # list markers
    s = DASHES.sub(", ", s)
    s = s.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    s = re.sub(r"\s+", " ", s).strip()
    return s or None


NOTE_HEAD = re.compile(
    r"যেভাবে ছাপা|যা নেই|নামগুলো|MarkLogic|প্রমাণ|evidence|সংশ্লিষ্ট|অফসেট|স্পট|নোট|টীকা|ত্রুটি|"
    r"যাচাই|সিদ্ধান্ত|উৎস|সংস্করণ|পর্যবেক্ষণ|মন্তব্য|প্রতিলিপি|চিত্র-বাহিত|অসংগতি|সমস্যা|note",
    re.I,
)


def paragraphs(text: str):
    """Join hard-wrapped lines into paragraphs so no sentence is cut in half.
    Text under editorial-note headings is skipped."""
    buf, skipping = [], False
    for line in text.splitlines():
        h = re.match(r"^\s{0,3}#{1,6}\s+(.*)", line)
        if h:
            skipping = bool(NOTE_HEAD.search(h.group(1)))
        if skipping:
            if buf:
                yield " ".join(buf)
                buf = []
            continue
        c = clean_line(line)
        if c is None:
            if buf:
                yield " ".join(buf)
                buf = []
            continue
        buf.append(c)
    if buf:
        yield " ".join(buf)


def good_sentence(s: str):
    s = re.sub(r"\s+([।?!,])", lambda m: m.group(1), s)
    s = re.sub(r",(?=\S)", ", ", s)
    s = re.sub(r"^[কখগঘঙচ][.)]\s*", "", s.strip())
    s = s.strip(" \"'")
    if ".." in s or "…" in s or "." in s:
        return None
    if not s.endswith(ALLOWED_END):
        return None
    if LATIN.search(s) or ARABIC.search(s) or DIGIT.search(s):
        return None
    if BLOCK.search(s):
        return None
    if re.search(r"[(){}\[\]/\\=+_#@&%<>|:;…]", s):
        return None
    if s.count('"') % 2 or s.count("'") % 2:
        return None
    letters = [c for c in s if c.isalpha() or BN.match(c)]
    if not letters or sum(1 for c in letters if BN.match(c)) / len(letters) < 0.98:
        return None
    words = s.split()
    if not 4 <= len(words) <= 22 or len(s) > 160:
        return None
    if re.search("্(?:[\\s'\"-]|$)", s):  # a bare hasanta, e.g. grammar 'পড়্'
        return None
    if sum(1 for w in words if len(w.strip("।?!,")) <= 1) > 0.3 * len(words):  # letter lists
        return None
    return s


def allowed_for_source(text: str, entry: dict) -> bool:
    """Islam books: keep only exercise questions. Their statements can be
    Qur'an / hadith / du'a translations, which must not go into a voice set."""
    if entry.get("questions_only"):
        return text.endswith("?") and '"' not in text
    if not entry.get("dialogue_ok") and ('"' in text or "'" in text):
        return False  # book files quote words in editorial notes; stories carry the dialogue
    return True


def units(s: str):
    """Coverage units: single letters, letter pairs, and conjunct clusters."""
    t = re.sub(r"[^ঀ-৿ ]", "", s)
    u = set(t.replace(" ", ""))
    u |= {t[i : i + 2] for i in range(len(t) - 1) if " " not in t[i : i + 2]}
    u |= set(re.findall(r"[ক-হড়-য়](?:্[ক-হড়-য়])+", t))
    return u


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=2000)
    ap.add_argument("--per-session", type=int, default=100)
    ap.add_argument("--max-share", type=float, default=0.12, help="max share of the set from one source")
    args = ap.parse_args()

    cfg_path = ROOT / "config" / "sources.json"
    if not cfg_path.exists():
        sys.exit("Copy config/sources.example.json to config/sources.json and fix the paths.")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    seen, rows = set(), []
    for entry in cfg["sources"]:
        tag = entry["tag"]
        n_before = len(rows)
        for f in source_files(entry):
            for c in paragraphs(read_text(f)):
                for sent in SENT_SPLIT.split(c):
                    g = good_sentence(sent)
                    if g and g not in seen and allowed_for_source(g, entry):
                        seen.add(g)
                        rows.append({"text": g, "source": tag, "file": f.name})
        print(f"{tag:28s} {len(rows) - n_before:6d} sentences")
    print(f"{'TOTAL':28s} {len(rows):6d}")

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "all_sentences.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 1) Story text first: the voice is mainly for storybooks.
    story_tags = set(cfg.get("always_include", []))
    chosen = [r for r in rows if r["source"] in story_tags]
    taken = {id(r) for r in chosen}
    covered = set()
    for r in chosen:
        covered |= units(r["text"])
    # 2) Greedy coverage: most new sound/letter units per sentence (rare units weigh more).
    freq = Counter(u for r in rows for u in units(r["text"]))
    pool = [r for r in rows if id(r) not in taken]
    for r in pool:
        r["_u"] = units(r["text"])
    cap = max(1, int(args.target * args.max_share))
    per_src = Counter(r["source"] for r in chosen)
    while pool and len(chosen) < args.target:
        best, best_score = None, 0.0
        for r in pool:
            if per_src[r["source"]] >= cap:
                continue
            new = r["_u"] - covered
            if not new:
                continue
            score = sum(1.0 / freq[u] for u in new) / len(r["text"]) ** 0.5
            if score > best_score:
                best, best_score = r, score
        if best is None:
            break
        chosen.append(best)
        covered |= best["_u"]
        per_src[best["source"]] += 1
        pool.remove(best)
    n_cov = len(chosen)
    # 3) Fill the rest round-robin across sources (random order inside each),
    #    preferring dialogue/questions, which teach expressive reading.
    import random
    random.seed(7)
    by_src = {}
    for r in pool:
        by_src.setdefault(r["source"], []).append(r)
    for lst in by_src.values():
        random.shuffle(lst)
        lst.sort(key=lambda r: 0 if '"' in r["text"] else 1)
    q_cap = int(0.15 * args.target)
    is_q = lambda r: r["text"].endswith("?")
    n_q = sum(1 for r in chosen if is_q(r))
    while len(chosen) < args.target and any(by_src.values()):
        for src in list(by_src):
            if len(chosen) >= args.target:
                break
            lst = by_src[src]
            if n_q >= q_cap:
                lst[:] = [r for r in lst if not is_q(r)]
            if lst and per_src[src] < cap:
                r = lst.pop(0)
                chosen.append(r)
                per_src[src] += 1
                n_q += is_q(r)
            elif lst:
                lst.clear()
    # interleave so each session mixes sources (no session is all science)
    random.shuffle(chosen)
    print(f"story sentences {len(taken)}, coverage picks {n_cov - len(taken)}, fill {len(chosen) - n_cov}")

    for i, r in enumerate(chosen, 1):
        r.pop("_u", None)
        r["id"] = f"s{i:04d}"
    with open(OUT / "selected.jsonl", "w", encoding="utf-8") as fh:
        for r in chosen:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    for old in OUT.glob("session_*.json"):
        old.unlink()
    n_sess = 0
    for k in range(0, len(chosen), args.per_session):
        n_sess += 1
        part = chosen[k : k + args.per_session]
        (OUT / f"session_{n_sess:02d}.json").write_text(
            json.dumps({"session": n_sess, "sentences": [{"id": r["id"], "text": r["text"]} for r in part]},
                       ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
    words = sum(len(r["text"].split()) for r in chosen)
    print(f"\nselected {len(chosen)} sentences, {words} words "
          f"(~{words / 130:.0f} min of speech), {n_sess} sessions")
    print(f"covered {len(covered)} of {len(freq)} sound/letter units")
    print("by source:", dict(per_src.most_common()))


if __name__ == "__main__":
    main()
