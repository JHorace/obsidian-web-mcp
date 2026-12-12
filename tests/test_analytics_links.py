"""What the broken-wikilink report counts as a link, and what a link can resolve to."""

import json
import time

import pytest

from obsidian_vault_mcp import server
from obsidian_vault_mcp.tools import analytics


@pytest.fixture
def vault(vault_dir):
    def write(path, text):
        target = vault_dir / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")

    write("people/Ada Lovelace.md", "---\naliases: [Ada, The Countess]\n---\n# Ada\n")
    return write


def _broken(**arguments):
    result = json.loads(server.vault_analytics_findings("broken_wikilinks", **arguments))
    assert "error" not in result
    return result["results"]


def _targets(**arguments):
    return [finding["target"] for finding in _broken(**arguments)]


# --- aliases --------------------------------------------------------------------------


@pytest.mark.parametrize("link,suggested", [
    ("[[Ada]]", "[[Ada Lovelace|Ada]]"),
    ("[[the countess]]", "[[Ada Lovelace|the countess]]"),
    ("[[Ada|her]]", "[[Ada Lovelace|her]]"),
    ("[[Ada#Life]]", "[[Ada Lovelace#Life|Ada]]"),
    ("| [[Ada\\|her]] |", "[[Ada Lovelace\\|her]]"),
])
def test_an_alias_link_is_named_with_the_link_that_works(vault, link, suggested):
    vault("a.md", link + "\n")
    [finding] = _broken()
    assert finding["status"] == "alias_not_linkable"
    assert finding["resolved_candidate"] == "people/Ada Lovelace.md"
    assert finding["suggested_link"] == suggested


def test_the_suggested_link_is_not_reported(vault):
    vault("a.md", "[[Ada]]\n")
    vault("a.md", _broken()[0]["suggested_link"])
    assert _broken() == []


def test_the_suggestion_uses_a_path_when_the_name_is_not_unique(vault):
    vault("ships/Ada Lovelace.md", "x")
    vault("a.md", "[[Ada]]")
    assert _broken()[0]["suggested_link"] == "[[people/Ada Lovelace|Ada]]"


def test_a_shared_alias_lists_the_notes_and_suggests_nothing(vault):
    vault("b.md", "---\naliases: Ada, B\n---\n")
    vault("a.md", "[[Ada]]")
    [finding] = _broken()
    assert sorted(finding["candidates"]) == ["b.md", "people/Ada Lovelace.md"]
    assert "suggested_link" not in finding


def test_a_note_name_wins_over_an_alias(vault):
    vault("x/Ada.md", "x")
    vault("a.md", "[[Ada]]")
    assert _broken() == []


def test_the_summary_counts_aliases_on_their_own(vault):
    vault("a.md", "[[Ada]] [[Nobody]]")
    findings = json.loads(server.vault_analytics_summary())["findings"]
    assert findings["broken_wikilinks"] == 2
    assert findings["broken_wikilinks_alias"] == 1
    assert findings["broken_wikilinks_missing_target"] == 1


@pytest.mark.parametrize("aliases", ["", "3", "{a: b}", "[null, 7, [x]]", "[[broken"])
def test_odd_alias_values_do_not_break_the_report(vault, aliases):
    vault("odd.md", f"---\naliases: {aliases}\n---\n")
    vault("a.md", "[[Nobody]]")
    assert "Nobody" in _targets()


# --- code is not a link ---------------------------------------------------------------


@pytest.mark.parametrize("text", [
    "`[[X]]`",
    "``a ` [[X]]``",
    "`one\n[[X]] two`",
    "```\n[[X]]\n```",
    "~~~~ md\n[[X]]\n~~~\n[[X]]\n~~~~",
    "- item\n  ```js\n  [[X]]\n  ```",
    "- ```\n  [[X]]\n  ```",
    "> ```\n> [[X]]\n> ```",
    "```\n[[X]] never closed",
])
def test_links_in_code_are_ignored(vault, text):
    vault("a.md", text)
    assert _targets() == []


@pytest.mark.parametrize("text", [
    "```\ncode\n```\n[[X]]",
    "`a` [[X]] `b`",
    "a stray ` tick [[X]]",
    "one ` tick\n\n[[X]] and ` another",
    "\\`[[X]]\\`",
    "```inline``` [[X]]",
])
def test_links_outside_code_are_still_found(vault, text):
    vault("a.md", text)
    assert _targets() == ["X"]


def test_many_unmatched_backticks_stay_fast():
    text = " ".join("`" * n for n in range(1, 1400))
    started = time.monotonic()
    analytics._link_text(text)
    assert time.monotonic() - started < 2


# --- positions ------------------------------------------------------------------------


def test_line_and_column_are_the_ones_in_the_file(vault):
    vault("a.md", "---\ntags: [x]\n---\n\n\n# T\n```\n[[C]]\n```\nsee `c` [[X]]\n")
    [finding] = _broken()
    assert (finding["line"], finding["column"]) == (10, 9)


# --- resolution -----------------------------------------------------------------------


def test_a_folder_report_knows_the_notes_outside_the_folder(vault):
    vault("top.md", "[[Not In Scope]]")
    vault("folder/a.md", "[[top]] [[Ada Lovelace]] [[Ada]] [[X]]")
    findings = {f["target"]: f["status"] for f in _broken(path_prefix="folder")}
    assert findings == {"Ada": "alias_not_linkable", "X": "missing_target"}


@pytest.mark.parametrize("link", [
    "[[deep/Delta]]", "[[Delta\\|shown]]", "[[v1.2 notes]]", "[[deep/v1.2 notes]]", "![[chart.png]]",
])
def test_links_obsidian_resolves_are_not_reported(vault, link):
    vault("sub/deep/Delta.md", "x")
    vault("sub/deep/v1.2 notes.md", "x")
    vault("sub/chart.png", "x")
    vault("a.md", link)
    assert _broken() == []


def test_a_wrong_folder_is_still_a_path_mismatch(vault):
    vault("sub/deep/Delta.md", "x")
    vault("a.md", "[[eep/Delta]] [[./deep/Delta]]")
    assert [f["status"] for f in _broken()] == ["repairable_path_mismatch"] * 2
