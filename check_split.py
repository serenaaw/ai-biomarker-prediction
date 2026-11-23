"""Proves that the split of app.py into modules was a pure move.

For the ORIGINAL app_before_split.py it collects the exact source text of every top-level function and class
(decorators included), every module-level assignment, and every other module-level statement. Each one must exist
in exactly one of the new files with identical text. Import lines are the only thing allowed to differ.
A second check compares every non-blank, non-import line (comments included) of the original with the new files.

Usage:  python check_split.py          (exit code 0 = pure move, 1 = something differs)
"""
import ast, collections, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ORIGINAL = os.path.join(HERE, "app_before_split.py")
NEW_FILES = ["app.py", "config.py", "db.py", "model.py", "preprocessing.py", "inference.py", "xai.py", "llm.py",
             "pdf_report.py", "ui/__init__.py", "ui/styles.py", "ui/components.py", "ui/screens.py", "ui/portal.py"]


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def items(src):
    """{key: exact source text} for every top-level non-import statement, plus the line numbers of import lines."""
    tree, lines = ast.parse(src), src.split("\n")
    out, import_lines, dupes = {}, set(), []
    for n in tree.body:
        start = n.decorator_list[0].lineno if getattr(n, "decorator_list", None) else n.lineno
        text = "\n".join(lines[start - 1:n.end_lineno])
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            import_lines.update(range(start, n.end_lineno + 1))
            continue
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            key = ("def/class", n.name)
        elif isinstance(n, (ast.Assign, ast.AnnAssign)):
            key = ("assignment", ast.get_source_segment(src, n.targets[0] if isinstance(n, ast.Assign) else n.target))
        else:
            key = ("statement", text)
        if key in out:
            dupes.append(key)
        out[key] = text
    return out, import_lines, dupes, tree


def content_lines(src, import_lines):
    return collections.Counter(l for i, l in enumerate(src.split("\n"), 1) if l.strip() and i not in import_lines)


def main():
    problems = []
    orig_src = read(ORIGINAL)
    orig, orig_imports, orig_dupes, _ = items(orig_src)

    where = collections.defaultdict(list)   # key -> [file, ...]
    new_text, new_lines = {}, collections.Counter()
    for rel in NEW_FILES:
        path = os.path.join(HERE, rel)
        if not os.path.exists(path):
            problems.append(f"missing file: {rel}")
            continue
        src = read(path)
        its, imps, dupes, tree = items(src)
        for d in dupes:
            problems.append(f"defined twice in {rel}: {d[1]}")
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names):
                problems.append(f"star import in {rel}: from {n.module} import *")
        for k, v in its.items():
            where[k].append(rel)
            new_text[k] = v
        new_lines += content_lines(src, imps)

    matched = 0
    for k, text in orig.items():
        files = where.get(k, [])
        if not files:
            problems.append(f"MISSING  {k[0]} {k[1][:70]!r}")
        elif len(files) > 1:
            problems.append(f"DUPLICATE {k[0]} {k[1][:70]!r} in {files}")
        elif new_text[k] != text:
            problems.append(f"CHANGED  {k[0]} {k[1][:70]!r} in {files[0]}")
        else:
            matched += 1
    for k, files in where.items():
        if k not in orig:
            problems.append(f"NEW (not in original) {k[0]} {k[1][:70]!r} in {files}")

    orig_lines = content_lines(orig_src, orig_imports)
    lost, added = orig_lines - new_lines, new_lines - orig_lines
    for l, c in lost.items():
        problems.append(f"line missing ({c}x): {l[:90]!r}")
    for l, c in added.items():
        problems.append(f"line added ({c}x): {l[:90]!r}")

    kinds = collections.Counter(k[0] for k in orig)
    print(f"original: {len(orig)} top-level items ({dict(kinds)}), {sum(orig_lines.values())} non-import lines")
    print(f"identical in exactly one new file: {matched}/{len(orig)}")
    print(f"non-import lines: original {sum(orig_lines.values())}, new files {sum(new_lines.values())}, "
          f"missing {sum(lost.values())}, added {sum(added.values())}")
    if problems:
        print(f"\n{len(problems)} problem(s):")
        for p in problems:
            print("  " + p)
        return 1
    print("RESULT: PASS - pure move (only import lines differ)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
