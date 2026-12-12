"""if_match: a write names the version it read and is refused when the file has moved on."""

import asyncio
import hashlib
import json
import os

import pytest
from mcp.server.fastmcp.exceptions import ToolError
from pydantic import ValidationError

from obsidian_vault_mcp import server, vault

NOTE = "test-note.md"


def _call(name, **arguments):
    """Call through FastMCP, the way a client does."""
    result = asyncio.run(server.mcp.call_tool(name, arguments))
    content = result[0] if isinstance(result, tuple) else result
    return json.loads(content[0].text)


def _read_hash(path=NOTE):
    return _call("vault_read", path=path)["metadata"]["content_hash"]


def _sync_changes(vault_dir, path=NOTE, text="changed on the phone\n"):
    """Another program replaces the file, keeping its mtime the way Obsidian Sync does."""
    target = vault_dir / path
    before = target.stat()
    target.write_text(text, encoding="utf-8")
    os.utime(target, ns=(before.st_atime_ns, before.st_mtime_ns))


# One call per write tool, each of which would change the note if it ran.
WRITES = {
    "vault_write": {"path": NOTE, "content": "mine\n"},
    "vault_edit": {"path": NOTE, "edits": [{"old_text": "e", "new_text": "E", "replace_all": True}]},
    "vault_append": {"path": NOTE, "content": "mine"},
    "vault_move": {"source": NOTE, "destination": "moved.md"},
    "vault_delete": {"path": NOTE, "confirm": True},
}


# --- reads hand out the version -------------------------------------------------------


def test_reads_return_the_hash_of_the_raw_bytes(vault_dir):
    (vault_dir / "crlf.md").write_bytes(b"one\r\ntwo\r\n")
    expected = hashlib.sha256(b"one\r\ntwo\r\n").hexdigest()
    single = _call("vault_read", path="crlf.md")
    assert single["metadata"]["content_hash"] == expected
    assert single["content"] == "one\ntwo\n"  # unchanged: read_text's newline translation
    batch = _call("vault_batch_read", paths=["crlf.md"], include_content=False)
    assert batch["files"][0]["metadata"]["content_hash"] == expected


# --- every write tool -----------------------------------------------------------------


@pytest.mark.parametrize("tool", WRITES)
def test_write_goes_through_when_unchanged(vault_dir, tool):
    before = (vault_dir / NOTE).read_text()
    result = _call(tool, **WRITES[tool], if_match=_read_hash().upper())
    assert "error" not in result
    assert not (vault_dir / NOTE).exists() or (vault_dir / NOTE).read_text() != before


@pytest.mark.parametrize("tool", WRITES)
def test_write_is_refused_when_changed(vault_dir, tool):
    stale = _read_hash()
    _sync_changes(vault_dir)
    result = _call(tool, **WRITES[tool], if_match=stale)
    assert result["conflict"] is True
    assert result["current_hash"] == _read_hash()
    assert "changed since it was read" in result["error"]
    assert (vault_dir / NOTE).read_text() == "changed on the phone\n"
    assert not list(vault_dir.rglob("*.tmp"))


@pytest.mark.parametrize("tool", ["vault_write", "vault_edit", "vault_append"])
def test_a_deleted_file_is_not_recreated(vault_dir, tool):
    stale = _read_hash()
    (vault_dir / NOTE).unlink()
    result = _call(tool, **WRITES[tool], if_match=stale)
    assert result["conflict"] is True
    assert result["current_hash"] is None
    assert not (vault_dir / NOTE).exists()


@pytest.mark.parametrize("tool", WRITES)
def test_without_if_match_nothing_changes(vault_dir, tool):
    _sync_changes(vault_dir, text="changed, with an e\n")
    assert "error" not in _call(tool, **WRITES[tool])


@pytest.mark.parametrize("tool", ["vault_write", "vault_edit", "vault_append"])
def test_the_returned_hash_chains_into_the_next_write(vault_dir, tool):
    result = _call(tool, **WRITES[tool])
    assert result["content_hash"] == _read_hash()
    assert "error" not in _call("vault_append", path=NOTE, content="more", if_match=result["content_hash"])


def test_merge_frontmatter_honours_if_match(vault_dir):
    stale = _read_hash()
    _sync_changes(vault_dir)
    result = _call("vault_write", path=NOTE, content="---\na: 1\n---\nx", merge_frontmatter=True, if_match=stale)
    assert result["conflict"] is True


@pytest.mark.parametrize("tool", ["vault_edit", "vault_move"])
def test_a_dry_run_refuses_what_the_write_would(vault_dir, tool):
    stale = _read_hash()
    _sync_changes(vault_dir)
    assert _call(tool, **WRITES[tool], dry_run=True, if_match=stale)["conflict"] is True


def test_batch_frontmatter_checks_each_file_on_its_own(vault_dir):
    stale, fresh = _read_hash(), _read_hash("subfolder/nested-note.md")
    _sync_changes(vault_dir)
    result = _call("vault_batch_frontmatter_update", updates=[
        {"path": NOTE, "fields": {"a": 1}, "if_match": stale},
        {"path": "subfolder/nested-note.md", "fields": {"a": 1}, "if_match": fresh},
        {"path": "no-frontmatter.md", "fields": {"a": 1}},
    ])["results"]
    assert [r["updated"] for r in result] == [False, True, True]
    assert result[0]["conflict"] is True
    assert result[1]["content_hash"] == _read_hash("subfolder/nested-note.md")
    assert (vault_dir / NOTE).read_text() == "changed on the phone\n"


def test_a_change_during_the_write_is_caught(vault_dir, monkeypatch):
    """The version is checked again right before the replace, not only on entry."""
    current = _read_hash()
    publish = vault._publish_mode

    def sync_lands_now(target, fd):
        publish(target, fd)
        _sync_changes(vault_dir)

    monkeypatch.setattr(vault, "_publish_mode", sync_lands_now)
    assert _call("vault_write", path=NOTE, content="mine\n", if_match=current)["conflict"] is True
    assert (vault_dir / NOTE).read_text() == "changed on the phone\n"
    assert not list(vault_dir.rglob("*.tmp"))


# --- bad input ------------------------------------------------------------------------


@pytest.mark.parametrize("value", ["", "abc", "z" * 64, "a" * 63, "a" * 65, "a" * 64 + "\n\nx"])
def test_a_malformed_hash_is_rejected(vault_dir, value):
    with pytest.raises(ValidationError):
        server.vault_edit(NOTE, [{"old_text": "e", "new_text": "x"}], if_match=value)
    with pytest.raises(ValidationError):
        server.vault_batch_frontmatter_update([{"path": NOTE, "fields": {}, "if_match": value}])


def test_if_match_contradicts_create_only(vault_dir):
    with pytest.raises(ValidationError, match="use one or the other"):
        server.vault_write("new.md", "x", overwrite=False, if_match="a" * 64)


def test_if_match_on_a_directory_is_an_error(vault_dir):
    result = _call("vault_move", source="subfolder", destination="elsewhere", if_match="a" * 64)
    assert "needs a file" in result["error"]
    assert (vault_dir / "subfolder").is_dir()


def test_if_match_does_not_widen_path_access(vault_dir):
    result = _call("vault_write", path="../outside.md", content="x", if_match="a" * 64)
    assert "error" in result and "current_hash" not in result


@pytest.mark.parametrize("tool,extra", [
    ("vault_write", {"if_unchanged": "x"}),
    ("vault_edit", {"dryrun": True}),
    ("vault_delete", {"ifMatch": "x"}),
])
def test_an_unknown_argument_is_refused_and_nothing_runs(vault_dir, tool, extra):
    before = (vault_dir / NOTE).read_text()
    with pytest.raises(ToolError, match=f"has no argument {next(iter(extra))}"):
        _call(tool, **WRITES[tool], **extra)
    assert (vault_dir / NOTE).read_text() == before


def test_an_unknown_key_in_a_batch_update_is_refused(vault_dir):
    with pytest.raises(ValidationError, match="unknown keys"):
        server.vault_batch_frontmatter_update([{"path": NOTE, "fields": {}, "ifMatch": "x"}])
