"""Vault analytics tools for hygiene and structural diagnostics.

Read-only, pure-filesystem diagnostics over the markdown in a vault: missing or
incomplete frontmatter, broken ``[[wikilinks]]``, near-duplicate tag variants,
and files that are not valid UTF-8. No plugin, no network, no subprocess, no new
config. Every walk is rooted at ``resolve_vault_path`` (or the vault root) so the
same traversal/dotfile guard every other tool uses applies here too, and the
standard ``EXCLUDED_DIRS`` (``.obsidian``, ``.trash``, ...) are skipped.
"""

import logging
import posixpath
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import NamedTuple

import frontmatter

from .. import config
from ..serialization import dumps
from ..vault import resolve_vault_path

logger = logging.getLogger(__name__)

WIKILINK_RE = re.compile(r"\[\[([^\]]+)\]\]")

# A frontmatter block at the very top of a note.
_FRONTMATTER_RE = re.compile(r"\A---[ \t]*\n(?:.*?\n)?---[ \t]*(?:\n|\Z)", re.DOTALL)
# A code fence, also inside a list item or a blockquote.
_FENCE_RE = re.compile(r"[ \t>]*(?:(?:[-*+]|\d+[.)])[ \t]+)*(`{3,}|~{3,})(.*)")
_NOT_NEWLINE_RE = re.compile(r"[^\n]")
_BLANK_LINE_RE = re.compile(r"\n[ \t]*\n")
_BACKTICKS_RE = re.compile(r"`+")

# Per-file read cap for analysis, aligned with the 1 MB write cap. A file over this is read
# only up to the cap (so top-of-file frontmatter still parses) and separately surfaced as an
# "oversized_files" finding -- one giant note can't spike memory on a tunnel-reachable server.
_MAX_ANALYZE_BYTES = config.MAX_CONTENT_SIZE


class LinkIndex(NamedTuple):
    """Every name a link can be matched against, lowercased, with the files it names."""

    basenames: dict[str, list[str]]
    paths: dict[str, str]
    aliases: dict[str, list[str]]


def _vault_root() -> Path:
    return config.VAULT_PATH.resolve()


def _iter_vault_files(path_prefix: str = "", pattern: str = "*") -> list[Path]:
    """Walk the vault (or a sub-prefix) yielding non-excluded, real files.

    ``resolve_vault_path`` enforces the traversal/dotfile/null-byte guard; an
    empty prefix walks the whole vault from its root.
    """
    root = resolve_vault_path(path_prefix) if path_prefix else _vault_root()
    if not root.is_dir():
        raise NotADirectoryError(f"Not a directory: {path_prefix}")

    files: list[Path] = []
    for path in root.rglob(pattern):
        if any(part in config.EXCLUDED_DIRS for part in path.parts):
            continue
        if path.is_symlink() or not path.is_file():
            continue
        files.append(path)
    return files


def _relative_to_vault_root(path: Path) -> str:
    return str(path.relative_to(_vault_root())).replace("\\", "/")


def _scan_encoding_issues(path_prefix: str = "", max_results: int = 100) -> list[dict]:
    """Return markdown files under the prefix that are not valid UTF-8."""
    issues: list[dict] = []
    for path in _iter_vault_files(path_prefix, "*.md"):
        try:
            path.read_text(encoding="utf-8")
        except UnicodeDecodeError as e:
            issues.append(
                {
                    "path": _relative_to_vault_root(path),
                    "position": e.start,
                    "reason": e.reason,
                }
            )
            if len(issues) >= max_results:
                break
    return issues


def _blank(text: str) -> str:
    """The same text with everything but its newlines replaced by spaces."""
    return _NOT_NEWLINE_RE.sub(" ", text)


def _blank_fences(text: str) -> str:
    """Blank fenced code blocks; one that is never closed runs to the end, as in Obsidian."""
    lines = text.split("\n")
    fence = ""
    for i, line in enumerate(lines):
        match = _FENCE_RE.match(line)
        if fence:
            # Closed by a fence of the same character, at least as long, with nothing after it.
            if match and match[1].startswith(fence) and not match[2].strip():
                fence = ""
            lines[i] = " " * len(line)
        elif match and not (match[1][0] == "`" and "`" in match[2]):
            fence = match[1]
            lines[i] = " " * len(line)
    return "\n".join(lines)


def _blank_inline_code(paragraph: str) -> str:
    """Blank `code spans`: a run of backticks up to the next run of the same length."""
    runs = [match.span() for match in _BACKTICKS_RE.finditer(paragraph)]
    if len(runs) < 2:
        return paragraph
    # closes[i]: the next run as long as run i. Filled from the back, so a note full of
    # unmatched backticks stays linear.
    closes: list[int | None] = [None] * len(runs)
    next_of_length: dict[int, int] = {}
    for i in range(len(runs) - 1, -1, -1):
        length = runs[i][1] - runs[i][0]
        closes[i] = next_of_length.get(length)
        next_of_length[length] = i

    out: list[str] = []
    position = i = 0
    while i < len(runs):
        close = closes[i]
        start = runs[i][0]
        if close is None or (start > 0 and paragraph[start - 1] == "\\"):
            i += 1
            continue
        end = runs[close][1]
        out += [paragraph[position:start], _blank(paragraph[start:end])]
        position = end
        i = close + 1
    out.append(paragraph[position:])
    return "".join(out)


def _link_text(raw: str) -> str:
    """The note with frontmatter and code blanked out, so only real links are left.

    Blanked, not removed: every offset, and so every reported line and column, is still
    the one in the file.
    """
    text = _FRONTMATTER_RE.sub(lambda match: _blank(match[0]), raw, count=1)
    text = _blank_fences(text)
    # A code span cannot cross a blank line.
    out: list[str] = []
    position = 0
    for gap in _BLANK_LINE_RE.finditer(text):
        out += [_blank_inline_code(text[position:gap.start()]), gap[0]]
        position = gap.end()
    out.append(_blank_inline_code(text[position:]))
    return "".join(out)


def _extract_aliases(frontmatter_data: dict) -> list[str]:
    """The note's aliases: a list, or a comma-separated string."""
    aliases = frontmatter_data.get("aliases") or []
    if isinstance(aliases, str):
        aliases = aliases.split(",")
    if not isinstance(aliases, list):
        return []
    return [str(alias).strip() for alias in aliases if alias is not None and str(alias).strip()]


def _load_posts(path_prefix: str = "") -> tuple[list[dict], LinkIndex]:
    """The notes under the prefix, and what links can resolve to across the whole vault.

    The index ignores the prefix: a note in the folder may link to any note outside it.
    """
    vault_root = _vault_root()
    in_scope = set(_iter_vault_files(path_prefix, "*.md"))
    vault_files = _iter_vault_files("", "*")
    files = [path for path in vault_files if path.suffix == ".md"]
    posts: list[dict] = []
    basename_index: dict[str, list[str]] = defaultdict(list)
    path_index: dict[str, str] = {}
    alias_index: dict[str, list[str]] = defaultdict(list)

    for path in vault_files:
        rel = str(path.relative_to(vault_root)).replace("\\", "/")
        basename_index[path.stem.lower()].append(rel)
        path_index[rel.lower()] = rel
        path_index[path.with_suffix("").relative_to(vault_root).as_posix().lower()] = rel

    for path in files:
        rel = str(path.relative_to(vault_root)).replace("\\", "/")
        # Cap the per-file read so one pathological note can't spike memory; an oversized
        # file is read only up to the cap (top-of-file frontmatter still parses).
        try:
            oversized = path.stat().st_size > _MAX_ANALYZE_BYTES
        except OSError:
            oversized = False
        try:
            if oversized:
                with path.open("r", encoding="utf-8", errors="ignore") as handle:
                    raw = handle.read(_MAX_ANALYZE_BYTES)
            else:
                raw = path.read_text(encoding="utf-8")
            post = frontmatter.loads(raw)
            metadata = dict(post.metadata)
        except UnicodeDecodeError:
            metadata = {}
            raw = ""
        except Exception:
            with path.open("r", encoding="utf-8", errors="ignore") as handle:
                raw = handle.read(_MAX_ANALYZE_BYTES)
            metadata = {}
        for alias in _extract_aliases(metadata):
            if rel not in alias_index[alias.lower()]:
                alias_index[alias.lower()].append(rel)
        if path in in_scope:
            posts.append(
                {
                    "path": rel,
                    "link_text": _link_text(raw),
                    "frontmatter": metadata,
                }
            )

    return posts, LinkIndex(basename_index, path_index, alias_index)


def _oversized_files(path_prefix: str = "", max_results: int = 100) -> list[dict]:
    """Markdown files larger than the analysis cap.

    Surfaced as a finding so a file that ``_load_posts`` only read up to the cap is visible
    rather than silently under-analysed.
    """
    vault_root = _vault_root()
    findings: list[dict] = []
    for path in _iter_vault_files(path_prefix, "*.md"):
        try:
            size = path.stat().st_size
        except OSError:
            continue
        if size > _MAX_ANALYZE_BYTES:
            rel = str(path.relative_to(vault_root)).replace("\\", "/")
            findings.append({"path": rel, "size_bytes": size, "limit_bytes": _MAX_ANALYZE_BYTES})
            if len(findings) >= max_results:
                break
    return findings


def _extract_tags(frontmatter_data: dict) -> list[str]:
    tags = frontmatter_data.get("tags", [])
    if isinstance(tags, str):
        return [tags]
    if isinstance(tags, list):
        return [str(tag) for tag in tags]
    return []


def _split_wikilink_target(target: str) -> str:
    clean = target.split("|", 1)[0]
    if "|" in target:
        clean = clean.removesuffix("\\")  # inside a table the pipe is written \|
    clean = clean.split("#", 1)[0].strip()
    return clean.replace("\\", "/")


def _normalize_relative_candidate(source_path: str, candidate: str) -> str | None:
    if not candidate:
        return ""

    if candidate.startswith("/"):
        normalized = posixpath.normpath(candidate.lstrip("/"))
    elif candidate.startswith("./") or candidate.startswith("../"):
        source_parent = posixpath.dirname(source_path)
        normalized = posixpath.normpath(posixpath.join(source_parent, candidate))
    else:
        normalized = posixpath.normpath(candidate)

    if normalized in ("", ".") or normalized.startswith("../"):
        return None
    return normalized


def _candidate_lookup_key(relative_candidate: str) -> str:
    if Path(relative_candidate).suffix:
        return relative_candidate.lower()
    return f"{relative_candidate}.md".lower()


def _classify_wikilink_target(
    source_path: str,
    target: str,
    index: LinkIndex,
) -> dict:
    clean = _split_wikilink_target(target)
    if not clean:
        return {"status": "ok_exact", "target": target}

    relative_candidate = _normalize_relative_candidate(source_path, clean)
    if relative_candidate is not None:
        exact_match = index.paths.get(_candidate_lookup_key(relative_candidate))
        if exact_match:
            return {
                "status": "ok_exact",
                "target": target,
                "resolved_candidate": exact_match,
            }

    # The whole name first: in [[v1.2 notes]] the dot is part of the title, not an extension.
    name = posixpath.basename(clean).lower()
    basename_matches = index.basenames.get(name) or index.basenames.get(Path(name).stem, [])
    if "/" not in clean and "." not in Path(clean).name:
        if len(basename_matches) == 1:
            result = {
                "status": "ok_basename",
                "target": target,
                "match_count": 1,
                "resolved_candidate": basename_matches[0],
            }
            return result
        if len(basename_matches) > 1:
            return {
                "status": "ambiguous_basename",
                "target": target,
                "match_count": len(basename_matches),
                "candidates": basename_matches[:5],
            }
        return _alias_match(target, clean, index) or {"status": "missing_target", "target": target}

    # Obsidian also resolves the end of a path: [[b/Note]] finds a/b/Note.md.
    if relative_candidate is not None and not clean.startswith(("/", "./", "../")):
        key = f"/{relative_candidate}".lower()
        ending = [path for path in basename_matches if path.lower().endswith((key, f"{key}.md"))]
        if len(ending) == 1:
            return {"status": "ok_path_ending", "target": target, "resolved_candidate": ending[0]}

    if "/" not in clean and (alias_match := _alias_match(target, clean, index)):
        return alias_match

    if len(basename_matches) == 1:
        result = {
            "status": "repairable_path_mismatch",
            "target": target,
            "match_count": 1,
            "resolved_candidate": basename_matches[0],
        }
        if relative_candidate is not None:
            result["requested_candidate"] = relative_candidate
        return result
    if len(basename_matches) > 1:
        result = {
            "status": "ambiguous_path_mismatch",
            "target": target,
            "match_count": len(basename_matches),
            "candidates": basename_matches[:5],
        }
        if relative_candidate is not None:
            result["requested_candidate"] = relative_candidate
        return result

    result = {"status": "missing_target", "target": target}
    if relative_candidate is not None:
        result["requested_candidate"] = relative_candidate
    return result


def _alias_match(target: str, clean: str, index: LinkIndex) -> dict | None:
    """The finding for a link that names a note by its alias, or None.

    Still a finding: Obsidian resolves links by file name only, so clicking [[Alias]]
    creates a new empty note. The link that works is [[Note|Alias]], which is suggested
    when one note has the alias.
    """
    notes = index.aliases.get(clean.lower(), [])
    if not notes:
        return None
    result = {"status": "alias_not_linkable", "target": target, "match_count": len(notes)}
    if len(notes) > 1:
        return {**result, "candidates": notes[:5]}
    note = notes[0]
    stem = Path(note).stem
    name = stem if len(index.basenames.get(stem.lower(), [])) == 1 else note.removesuffix(".md")
    link, pipe, shown = target.partition("|")
    escape = "\\" if pipe and link.endswith("\\") else ""
    _, hash_, heading = link.removesuffix("\\").partition("#")
    return {
        **result,
        "resolved_candidate": note,
        "suggested_link": f"[[{name}{hash_}{heading}{escape}|{shown if pipe else clean}]]",
    }


def _iter_wikilink_matches(text: str) -> list[dict]:
    matches: list[dict] = []
    for match in WIKILINK_RE.finditer(text):
        start = match.start()
        line = text.count("\n", 0, start) + 1
        line_start = text.rfind("\n", 0, start)
        column = start + 1 if line_start == -1 else start - line_start
        matches.append(
            {
                "target": match.group(1),
                "line": line,
                "column": column,
            }
        )
    return matches


def _frontmatter_missing(posts: list[dict]) -> list[dict]:
    return [{"path": post["path"]} for post in posts if not post["frontmatter"]]


def _required_frontmatter_missing(posts: list[dict], required_fields: list[str]) -> list[dict]:
    if not required_fields:
        return []
    findings = []
    for post in posts:
        missing = [field for field in required_fields if field not in post["frontmatter"]]
        if missing:
            findings.append({"path": post["path"], "missing_fields": missing})
    return findings


def _broken_wikilinks(
    posts: list[dict],
    index: LinkIndex,
) -> list[dict]:
    findings = []
    for post in posts:
        for match in _iter_wikilink_matches(post["link_text"]):
            classification = _classify_wikilink_target(post["path"], match["target"], index)
            if not classification["status"].startswith("ok_"):
                findings.append(
                    {
                        "path": post["path"],
                        "line": match["line"],
                        "column": match["column"],
                        **classification,
                    }
                )
    return findings


def _broken_wikilink_breakdown(findings: list[dict]) -> dict[str, int]:
    counts = Counter(item["status"] for item in findings)
    return {
        "total": len(findings),
        "repairable": counts.get("repairable_path_mismatch", 0),
        "missing_target": counts.get("missing_target", 0),
        "alias": counts.get("alias_not_linkable", 0),
        "ambiguous": counts.get("ambiguous_basename", 0) + counts.get("ambiguous_path_mismatch", 0),
    }


def _suspicious_tag_variants(posts: list[dict]) -> list[dict]:
    raw_by_normalized: dict[str, set[str]] = defaultdict(set)
    usage_count: Counter[str] = Counter()
    for post in posts:
        for tag in _extract_tags(post["frontmatter"]):
            normalized = tag.strip().lower()
            if not normalized:
                continue
            raw_by_normalized[normalized].add(tag)
            usage_count[normalized] += 1

    findings = []
    for normalized, variants in raw_by_normalized.items():
        if len(variants) > 1:
            findings.append(
                {
                    "normalized_tag": normalized,
                    "variants": sorted(variants),
                    "usage_count": usage_count[normalized],
                }
            )
    return sorted(findings, key=lambda item: (-item["usage_count"], item["normalized_tag"]))


def vault_analytics_summary(
    path_prefix: str = "",
    required_frontmatter: list[str] | None = None,
    max_examples: int = 3,
) -> str:
    """Return a compact analytics summary for vault hygiene."""
    try:
        posts, index = _load_posts(path_prefix)
        encoding_issues = _scan_encoding_issues(path_prefix, max_results=1000)
        oversized = _oversized_files(path_prefix, max_results=1000)
        frontmatter_missing = _frontmatter_missing(posts)
        required_missing = _required_frontmatter_missing(posts, required_frontmatter or [])
        broken_wikilinks = _broken_wikilinks(posts, index)
        broken_wikilink_breakdown = _broken_wikilink_breakdown(broken_wikilinks)
        suspicious_tags = _suspicious_tag_variants(posts)

        summary = {
            "path_prefix": path_prefix,
            "file_count": len(posts),
            "findings": {
                "frontmatter_missing": len(frontmatter_missing),
                "required_frontmatter_missing": len(required_missing),
                "broken_wikilinks": broken_wikilink_breakdown["total"],
                "broken_wikilinks_repairable": broken_wikilink_breakdown["repairable"],
                "broken_wikilinks_missing_target": broken_wikilink_breakdown["missing_target"],
                "broken_wikilinks_alias": broken_wikilink_breakdown["alias"],
                "broken_wikilinks_ambiguous": broken_wikilink_breakdown["ambiguous"],
                "suspicious_tag_variants": len(suspicious_tags),
                "encoding_issues": len(encoding_issues),
                "oversized_files": len(oversized),
            },
            "examples": {
                "frontmatter_missing": frontmatter_missing[:max_examples],
                "required_frontmatter_missing": required_missing[:max_examples],
                "broken_wikilinks": broken_wikilinks[:max_examples],
                "suspicious_tag_variants": suspicious_tags[:max_examples],
                "encoding_issues": encoding_issues[:max_examples],
                "oversized_files": oversized[:max_examples],
            },
        }
        return dumps(summary)
    except ValueError as e:
        return dumps({"error": str(e), "path_prefix": path_prefix})
    except Exception as e:
        logger.error(f"vault_analytics_summary error for {path_prefix!r}: {e}")
        return dumps({"error": str(e), "path_prefix": path_prefix})


def vault_analytics_findings(
    category: str,
    path_prefix: str = "",
    required_frontmatter: list[str] | None = None,
    max_results: int = 50,
) -> str:
    """Return detailed findings for one analytics category."""
    try:
        posts, index = _load_posts(path_prefix)
        required_frontmatter = required_frontmatter or []
        category_map = {
            "frontmatter_missing": lambda: _frontmatter_missing(posts),
            "required_frontmatter_missing": lambda: _required_frontmatter_missing(posts, required_frontmatter),
            "broken_wikilinks": lambda: _broken_wikilinks(posts, index),
            "suspicious_tag_variants": lambda: _suspicious_tag_variants(posts),
            "encoding_issues": lambda: _scan_encoding_issues(path_prefix, max_results=max_results),
            "oversized_files": lambda: _oversized_files(path_prefix, max_results=max_results),
        }
        if category not in category_map:
            return dumps(
                {
                    "error": (
                        "Unsupported category. Use one of: frontmatter_missing, "
                        "required_frontmatter_missing, broken_wikilinks, "
                        "suspicious_tag_variants, encoding_issues, oversized_files"
                    ),
                    "category": category,
                }
            )

        findings = category_map[category]()
        return dumps(
            {
                "category": category,
                "path_prefix": path_prefix,
                "required_frontmatter": required_frontmatter,
                "count": len(findings),
                "results": findings[:max_results],
                "truncated": len(findings) > max_results,
            }
        )
    except ValueError as e:
        return dumps({"error": str(e), "category": category, "path_prefix": path_prefix})
    except Exception as e:
        logger.error(f"vault_analytics_findings error for {category!r}/{path_prefix!r}: {e}")
        return dumps({"error": str(e), "category": category, "path_prefix": path_prefix})
