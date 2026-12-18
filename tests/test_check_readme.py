"""check_readme.py must pass on a faithful README and fail on a tampered one."""
import os
import sys

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))


@pytest.fixture(autouse=True)
def in_repo_root(monkeypatch):
    monkeypatch.chdir(ROOT)


def make_readme(tables, prose):
    body = [prose]
    for k, v in tables.items():
        body.append(f"<!-- table:{k} -->\n{v}\n<!-- /table:{k} -->")
    return "\n\n".join(body) + "\n"


def run_check(tmp_path, text):
    import check_readme
    p = tmp_path / "README.md"
    p.write_text(text)
    check_readme.README = str(p)
    try:
        check_readme.main()
        return True
    except SystemExit as e:
        return e.code == 0


def test_faithful_readme_passes(tmp_path):
    from make_report import build_numbers, build_tables
    t = build_tables()
    tf = build_numbers()["tfidf"]["strict"]
    assert run_check(tmp_path, make_readme(t, f"TF-IDF reaches {tf}% with 95% intervals."))


def test_changed_table_cell_fails(tmp_path):
    from make_report import build_tables
    t = build_tables()
    t["main"] = t["main"].replace("91.1", "92.1", 1)
    assert not run_check(tmp_path, make_readme(t, "Summary."))


def test_missing_table_fails(tmp_path):
    from make_report import build_tables
    t = build_tables()
    t.pop("mcnemar")
    assert not run_check(tmp_path, make_readme(t, "Summary."))


def test_unbacked_prose_number_fails(tmp_path):
    from make_report import build_tables
    assert not run_check(tmp_path, make_readme(build_tables(), "The adapter reaches 97.3% accuracy."))
