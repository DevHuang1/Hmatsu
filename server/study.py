"""Study-pack generators for Hmatsu: quiz, flashcards, mind map, Anki export.

Pure stdlib and deliberately free of server imports (no DB, no HTTP), so the
same code can run in unit tests, the web UI's backend and a future CLI.

Input is the `structured` notes dict produced by the server's structuring step
(see _NOTES_SCHEMA in server.py): title, summary, key_points, topics, homework,
vocabulary [{term, note}], questions and sections [{heading, items}].

Every generator tolerates missing or malformed input: unknown types are
ignored and an empty dict yields an empty (but valid) result.
"""
import csv
import hashlib
import io
import json
import os
import random
import re
import tempfile

# Telegram poll limits are enforced by the server before sending, but keeping
# generated questions short keeps the JSON usable in the UI too.
_MAX_QUESTION_CHARS = 300
_MAX_OPTION_CHARS = 200

_ARROW = "→"


# ------------------------------------------------------------------ helpers
def _structured(value):
    """The notes dict, or an empty dict for None/malformed input."""
    return value if isinstance(value, dict) else {}


def _text(value):
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float)):
        return str(value)
    return ""


def _clean(value):
    """One line of text: whitespace collapsed, markdown-safe for one field."""
    return re.sub(r"\s+", " ", _text(value)).strip()


def _truncate(text, limit):
    text = _clean(text)
    if len(text) <= limit:
        return text
    return text[:limit - 1].rstrip() + "…"


def _items(value):
    """A list of non-empty strings from a possibly malformed field."""
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if not isinstance(value, (list, tuple)):
        return []
    out = []
    for entry in value:
        text = _clean(entry)
        if text:
            out.append(text)
    return out


def _sections(structured):
    out = []
    for sec in structured.get("sections") or []:
        if not isinstance(sec, dict):
            continue
        heading = _clean(sec.get("heading"))
        items = _items(sec.get("items"))
        if heading and items:
            out.append({"heading": heading, "items": items})
    return out


def _vocabulary(structured):
    out = []
    for entry in structured.get("vocabulary") or []:
        if not isinstance(entry, dict):
            continue
        term = _clean(entry.get("term"))
        note = _clean(entry.get("note") or entry.get("meaning")
                     or entry.get("definition") or entry.get("translation"))
        if term and note:
            out.append((term, note))
    return out


def _seed(structured):
    payload = json.dumps(structured or {}, sort_keys=True, ensure_ascii=False,
                         default=str)
    return int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16], 16)


def _rng(structured):
    return random.Random(_seed(structured))


def _norm(value):
    return re.sub(r"\s+", " ", _clean(value)).casefold()


def _same_band(candidate, correct):
    """Roughly the same length -> plausible distractor."""
    a, b = len(candidate), max(1, len(correct))
    return 0.5 <= a / float(b) <= 2.0


def _rank_distractors(correct, pool, rng):
    """Unique candidates, same length band first, then closest length.

    `rng` only breaks ties (the seed comes from the notes content), so the
    same session always ranks the same way.
    """
    seen = {_norm(correct)}
    unique = []
    for raw in pool:
        cand = _clean(raw)
        key = _norm(cand)
        if not cand or key in seen:
            continue
        seen.add(key)
        unique.append(cand)
    rng.shuffle(unique)
    unique.sort(key=lambda c: (0 if _same_band(c, correct) else 1,
                               abs(len(c) - len(correct))))
    return unique


def _options_with_correct(correct, pool, rng, count=4):
    """[options] + correct_index, or None when fewer than `count` distinct."""
    correct = _clean(correct)
    if not correct:
        return None
    options = [correct]
    seen = {_norm(correct)}
    for cand in _rank_distractors(correct, pool, rng):
        if _norm(cand) in seen:
            continue
        seen.add(_norm(cand))
        options.append(cand)
        if len(options) >= count:
            break
    if len(options) < count:
        return None
    rng.shuffle(options)
    return options, options.index(correct)


def _tokens(text):
    """Matching tokens: ASCII words plus character bigrams for Burmese (and
    other non-Latin scripts, which do not split on spaces)."""
    text = _clean(text).lower()
    out = set(re.findall(r"[a-z0-9]{3,}", text))
    for run in re.findall(r"[^\x00-\x7f]+", text):
        run = re.sub(r"\s+", "", run)
        out.update(run[i:i + 2] for i in range(max(0, len(run) - 1)))
    return out


def _answer_pool(structured):
    pool = []
    for sec in _sections(structured):
        pool.extend(sec["items"])
    pool.extend(_items(structured.get("key_points")))
    summary = _clean(structured.get("summary"))
    if summary:
        pool.extend(s.strip() for s in re.split(r"(?<=[.!?။])\s+", summary)
                    if s.strip())
    return pool


def _best_answer(question, structured):
    """Best-effort answer for an open question from sections/key points.

    Returns "" when nothing shares enough words with the question.
    """
    q_tokens = _tokens(question)
    if not q_tokens:
        return ""
    best, best_score = "", 0
    for cand in _answer_pool(structured):
        score = len(q_tokens & _tokens(cand))
        if score > best_score:
            best, best_score = cand, score
    if best_score >= 2 or (best_score == 1 and len(q_tokens) <= 3):
        return best
    return ""


_TOPIC_STOP = {
    "is", "are", "was", "were", "be", "being", "been", "has", "have", "had",
    "can", "could", "will", "would", "should", "must", "may", "might",
    "converts", "converted", "produces", "produced", "uses", "used", "means",
    "refers", "includes", "occurs", "happens", "helps", "allows", "needs",
    "requires", "shows", "gives", "makes", "takes", "becomes", "contains",
}


def _topic_of(point):
    """A short topic phrase for 'What did the lecture say about X?'."""
    text = re.sub(r"^[-*•\d.\s]+", "", _clean(point))
    for sep in (":", "：", " - ", " – ", " — ", "="):
        if sep in text:
            head = text.split(sep, 1)[0].strip()
            if 3 <= len(head) <= 60:
                return head
    words = text.split()
    for i, word in enumerate(words[1:], 1):
        if word.strip(".,;:!?()[]").lower() in _TOPIC_STOP:
            return _truncate(" ".join(words[:i]), 60)
    if len(words) > 6:
        return _truncate(" ".join(words[:6]), 60)
    return _truncate(text, 60) or "this topic"


# --------------------------------------------------------------------- quiz
def _quiz_items(structured, rng):
    """All candidate quiz items, before de-duplication and shuffling."""
    out = []

    vocab = _vocabulary(structured)
    meanings = [note for _term, note in vocab]
    for term, meaning in vocab:
        question = _truncate(f"What does “{term}” mean?", _MAX_QUESTION_CHARS)
        built = _options_with_correct(
            meaning,
            meanings + _items(structured.get("key_points"))
            + [i for sec in _sections(structured) for i in sec["items"]],
            rng)
        if built:
            out.append({"question": question,
                        "options": built[0],
                        "correct_index": built[1],
                        "explanation": _truncate(
                            f"Vocabulary from the lecture: {term} = {meaning}", 200)})

    points = _items(structured.get("key_points"))
    section_items = [i for sec in _sections(structured) for i in sec["items"]]
    for point in points:
        topic = _topic_of(point)
        question = _truncate(f"What did the lecture say about {topic}?",
                             _MAX_QUESTION_CHARS)
        built = _options_with_correct(point, points + meanings + section_items, rng)
        if built:
            out.append({"question": question,
                        "options": built[0],
                        "correct_index": built[1],
                        "explanation": _truncate(point, 200)})

    for question in _items(structured.get("questions")):
        answer = _best_answer(question, structured)
        if not answer:
            continue
        built = _options_with_correct(answer, _answer_pool(structured), rng)
        if built:
            out.append({"question": _truncate(question, _MAX_QUESTION_CHARS),
                        "options": built[0],
                        "correct_index": built[1],
                        "explanation": _truncate(answer, 200)})

    for sec in _sections(structured):
        for item in sec["items"]:
            question = _truncate(
                f"Which point was covered under “{sec['heading']}”?",
                _MAX_QUESTION_CHARS)
            built = _options_with_correct(item, section_items + points + meanings, rng)
            if built:
                out.append({"question": question,
                            "options": built[0],
                            "correct_index": built[1]})
    return out


def make_quiz(structured, limit=8):
    """Multiple-choice quiz items from the notes.

    Returns [{question, options (4), correct_index, explanation?}], exactly
    one correct option each, in a deterministic order seeded by the notes
    content (the same session always yields the same quiz).
    """
    structured = _structured(structured)
    try:
        limit = max(1, int(limit))
    except (TypeError, ValueError):
        limit = 8
    rng = _rng(structured)
    candidates = _quiz_items(structured, rng)
    seen_questions = set()
    unique = []
    for item in candidates:
        key = _norm(item["question"])
        if key in seen_questions:
            continue
        seen_questions.add(key)
        unique.append(item)
    rng.shuffle(unique)
    return unique[:limit]


# --------------------------------------------------------------- flashcards
def _cloze(point):
    """'Photosynthesis converts ____ into glucose.' from a key point."""
    point = _clean(point)
    candidates = re.findall(r"[A-Za-z0-9]{4,}", point) or \
        re.findall(r"[\u1000-\u109f]{3,}", point)
    if not candidates:
        return f"Recall: {_truncate(point, 80)}"
    term = max(candidates, key=len)
    front = point.replace(term, "____", 1)
    return front if front != point else f"Recall: {_truncate(point, 80)}"


def make_flashcards(structured, limit=20):
    """Anki-style cards from vocabulary, open questions and key points.

    Returns [{front, back, tags}] (tags is a space-separated string, the Anki
    convention). Deterministic; malformed notes simply yield fewer cards.
    """
    structured = _structured(structured)
    try:
        limit = max(1, int(limit))
    except (TypeError, ValueError):
        limit = 20
    cards, seen = [], set()

    def add(front, back, tags):
        front, back = _clean(front), _clean(back)
        if not front or not back:
            return
        key = (_norm(front), _norm(back))
        if key in seen:
            return
        seen.add(key)
        cards.append({"front": front, "back": back, "tags": tags})

    for term, note in _vocabulary(structured):
        add(term, note, "hmatsu vocabulary")
    for question in _items(structured.get("questions")):
        answer = _best_answer(question, structured)
        if not answer:
            summary = _clean(structured.get("summary"))
            answer = (re.split(r"(?<=[.!?။])\s+", summary)[0]
                      if summary else "Review the class notes.")
        add(question, answer, "hmatsu questions")
    for point in _items(structured.get("key_points")):
        add(_cloze(point), point, "hmatsu key-points")
    return cards[:limit]


# ------------------------------------------------------------------ mindmap
def _mermaid_text(value, limit=80):
    """Mermaid mindmap node text: no brackets/quotes/newlines, no `::`."""
    text = _clean(value)
    text = re.sub(r"[()\[\]{}<>\"'`]", "", text)
    text = text.replace("::", ":")
    text = re.sub(r"\s+", " ", text).strip()
    return _truncate(text, limit)


def make_mindmap(structured):
    """A Mermaid `mindmap` fenced in markdown: title root, one branch per
    section heading (up to 5 items), plus Topics and Homework branches."""
    structured = _structured(structured)
    title = _mermaid_text(structured.get("title") or "Class notes", 60) or "Class notes"
    lines = ["```mermaid", "mindmap", f"  root(({title}))"]
    for sec in _sections(structured)[:8]:
        heading = _mermaid_text(sec.get("heading"))
        if not heading:
            continue
        lines.append(f"    {heading}")
        for item in sec["items"][:5]:
            node = _mermaid_text(item)
            if node:
                lines.append(f"      {node}")
    topics = [_mermaid_text(t) for t in _items(structured.get("topics"))]
    topics = [t for t in topics if t]
    if topics:
        lines.append("    Topics")
        lines += [f"      {t}" for t in topics[:8]]
    homework = _items(structured.get("homework")) or _items(structured.get("action_items"))
    homework = [_mermaid_text(h) for h in homework]
    homework = [h for h in homework if h]
    if homework:
        lines.append("    Homework")
        lines += [f"      {h}" for h in homework[:8]]
    lines.append("```")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------- anki export
def cards_to_anki_csv(cards):
    """Anki-importable CSV rows: front,back,tags.

    Uses the stdlib csv writer, so commas, quotes and newlines inside a field
    are quoted/escaped correctly. No header row: in Anki's import dialog map
    the three columns to Front, Back and Tags.
    """
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
    for card in cards or []:
        if not isinstance(card, dict):
            continue
        front = _text(card.get("front"))
        back = _text(card.get("back"))
        if not front and not back:
            continue
        tags = card.get("tags") or ""
        if isinstance(tags, (list, tuple)):
            tags = " ".join(_text(t) for t in tags if _text(t))
        writer.writerow([front, back, _text(tags)])
    return buf.getvalue()


def _anki_id(text):
    """Stable positive 64-bit-ish id: re-imports update the same deck/model."""
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:12], 16)


def build_apkg(cards, deck_name="Hmatsu"):
    """A .apkg file as bytes, using genanki when it is installed.

    genanki is an optional dependency (it is not in requirements.txt), so a
    deployment without it gets a clear RuntimeError and the server falls back
    to the CSV export.
    """
    try:
        import genanki
    except ImportError as exc:
        raise RuntimeError(
            "genanki is not installed, so .apkg export is unavailable; "
            "install it with `pip install genanki` or use the CSV export") from exc
    deck_name = _clean(deck_name) or "Hmatsu"
    model = genanki.Model(
        _anki_id("athan-basic-model"),
        "Hmatsu Basic",
        fields=[{"name": "Front"}, {"name": "Back"}],
        templates=[{
            "name": "Card 1",
            "qfmt": "{{Front}}",
            "afmt": "{{FrontSide}}<hr id=\"answer\">{{Back}}",
        }])
    deck = genanki.Deck(_anki_id("athan-deck:" + deck_name), deck_name)
    for card in cards or []:
        if not isinstance(card, dict):
            continue
        front, back = _text(card.get("front")), _text(card.get("back"))
        if not front and not back:
            continue
        tags = card.get("tags") or ""
        if isinstance(tags, str):
            tags = tags.split()
        elif not isinstance(tags, (list, tuple)):
            tags = []
        deck.add_note(genanki.Note(model=model, fields=[front, back],
                                   tags=[_text(t) for t in tags if _text(t)]))
    package = genanki.Package(deck)
    fd, path = tempfile.mkstemp(suffix=".apkg")
    os.close(fd)
    try:
        package.write_to_file(path)
        with open(path, "rb") as fh:
            return fh.read()
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


# --------------------------------------------------------------------- pack
def make_study_pack(structured):
    """Everything the UI needs for one session: quiz, flashcards, mind map."""
    structured = _structured(structured)
    return {
        "quiz": make_quiz(structured),
        "flashcards": make_flashcards(structured),
        "mindmap": make_mindmap(structured),
    }
