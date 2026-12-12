"""vault_batch_frontmatter_update changes the fields it was given and nothing else."""

import json

import frontmatter
import pytest

from obsidian_vault_mcp import server

NOTE = """---
title: "Quoted"  # why it is quoted
status: open
aliases: [B, A]
tags:
  - zeta
  - alpha
pinned: yes
---

# Heading

body, with trailing blank lines


"""


def _update(vault_dir, text, **fields):
    (vault_dir / "n.md").write_text(text, encoding="utf-8")
    [result] = json.loads(server.vault_batch_frontmatter_update([{"path": "n.md", "fields": fields}]))["results"]
    return result, (vault_dir / "n.md").read_text(encoding="utf-8")


def test_only_the_named_field_changes(vault_dir):
    result, after = _update(vault_dir, NOTE, status="done")
    assert result["updated"] is True
    assert after == NOTE.replace("status: open", "status: done")


def test_a_new_field_goes_last(vault_dir):
    _, after = _update(vault_dir, NOTE, rating=5)
    assert after == NOTE.replace("pinned: yes\n", "pinned: yes\nrating: 5\n")


def test_a_note_without_frontmatter_gains_it_and_keeps_its_body(vault_dir):
    _, after = _update(vault_dir, "\n  indented\n\ntext\n\n", status="new")
    assert after == "---\nstatus: new\n---\n\n  indented\n\ntext\n\n"


@pytest.mark.parametrize("value", [
    "yes", "off", "null", "~", "12", "1.5", "1:30", "2026-12-12", "", " padded ", "[[Note]]", "a: b", "# x",
    "Ünïcode", "it's", "two\nlines", "---", ["yes", "plain", "2026-12-12"], {"k": "no"}, True, None, 3, [],
])
def test_a_value_reads_back_as_it_was_sent(vault_dir, value):
    result, after = _update(vault_dir, NOTE, field=value)
    assert result["updated"] is True
    assert frontmatter.loads(after).metadata["field"] == value
    read = json.loads(server.vault_read("n.md"))
    assert read["frontmatter"]["field"] == value


@pytest.mark.parametrize("text,message", [
    ("---\na: [unclosed\n---\nbody\n", "Malformed YAML"),
    ("---\na: 1\nno closing fence\n", "Malformed YAML"),
    ("---\n- a\n- list\n---\nbody\n", "not a set of fields"),
    ("---\njust text\n---\nbody\n", "not a set of fields"),
])
def test_frontmatter_it_cannot_update_is_left_alone(vault_dir, text, message):
    result, after = _update(vault_dir, text, status="x")
    assert result["updated"] is False
    assert message in result["error"]
    assert after == text
