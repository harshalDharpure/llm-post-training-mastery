"""Check public Markdown links, fenced examples, and stable question numbers."""

from collections import Counter
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
FENCE = re.compile(r"^ {0,3}(\x60{3,}|~{3,})(.*)$")
LINK = re.compile(r"\]\((<[^>]+>|[^\s()]+)\)")
QUESTION = re.compile(r"^#{2,3} Q(\d+)\.")


def inspect(file: Path, check_questions: bool) -> tuple[list[str], list[int]]:
    errors = []
    questions = []
    active_fence = None
    opening_line = 0
    for number, line in enumerate(file.read_text(encoding="utf-8").splitlines(), 1):
        fence = FENCE.match(line)
        if active_fence:
            if (
                fence
                and fence[1][0] == active_fence[0]
                and len(fence[1]) >= len(active_fence)
                and not fence[2].strip()
            ):
                active_fence = None
            continue
        if fence:
            active_fence, opening_line = fence[1], number
            continue

        question = QUESTION.match(line)
        if check_questions and question:
            questions.append(int(question[1]))
        for match in LINK.finditer(line):
            target = urlsplit(match[1].strip("<>"))
            if target.scheme or target.netloc or not target.path:
                continue
            destination = (file.parent / unquote(target.path)).resolve()
            if not destination.is_relative_to(ROOT) or not destination.exists():
                errors.append(f"{file.relative_to(ROOT)}:{number}: unresolved link {match[1]}")

    if active_fence:
        errors.append(f"{file.relative_to(ROOT)}:{opening_line}: unclosed code fence")
    return errors, questions


def main() -> None:
    study_docs = sorted((ROOT / "docs").rglob("*.md"))
    project_docs = sorted(ROOT.glob("*.md")) + sorted((ROOT / ".github").rglob("*.md"))
    files = study_docs + project_docs
    errors = []
    questions = Counter()
    for file in files:
        file_errors, file_questions = inspect(file, file.is_relative_to(ROOT / "docs"))
        errors.extend(file_errors)
        questions.update(file_questions)

    required = set(range(1, 2001))
    missing = sorted(required - questions.keys())
    unexpected = sorted(questions.keys() - required)
    duplicated = sorted(question for question, count in questions.items() if count > 1)
    if missing or unexpected or duplicated:
        errors.append(f"Question IDs: missing={missing}, unexpected={unexpected}, duplicated={duplicated}")
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Checked {len(files)} Markdown files and {len(questions)} unique question IDs.")


if __name__ == "__main__":
    main()
