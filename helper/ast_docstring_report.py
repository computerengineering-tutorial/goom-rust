#!/usr/bin/env python3
"""AST-based Rust docstring coverage analyzer for the goom-rust repository.

Uses tree-sitter-rust to parse every Rust source file, inspect all declarations
(modules, structs, enums, unions, traits, functions, methods, type aliases,
constants, statics, macros, and optionally struct fields / enum variants), and
report every item missing a doc comment (`///`, `//!`, `/** */`, `/*! */`, or
`#[doc = ...]`).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import tree_sitter
import tree_sitter_rust

ITEM_NODE_TYPES = {
    "mod_item": "mod",
    "struct_item": "struct",
    "enum_item": "enum",
    "union_item": "union",
    "trait_item": "trait",
    "function_item": "fn",
    "function_signature_item": "fn_sig",
    "type_item": "type",
    "const_item": "const",
    "static_item": "static",
    "macro_definition": "macro",
    "associated_type": "assoc_type",
}

FIELD_NODE_TYPES = {
    "field_declaration": "field",
    "enum_variant": "variant",
}


@dataclass
class AstItem:
    """Represents a single Rust AST item and its docstring status."""

    file: str
    crate: str
    category: str
    line: int
    kind: str
    name: str
    visibility: str
    context: str
    is_test: bool
    has_doc: bool


def node_text(src: bytes, node: tree_sitter.Node | None) -> str:
    """Return UTF-8 text for a tree-sitter node."""
    if node is None:
        return ""
    return src[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def is_outer_doc_comment(text: str) -> bool:
    """Return True if a comment node text is an outer Rust doc comment."""
    stripped = text.lstrip()
    if stripped.startswith("///") and not stripped.startswith("////"):
        return True
    if stripped.startswith("/**") and not stripped.startswith("/***") and stripped != "/**/":
        return True
    return False


def is_inner_doc_comment(text: str) -> bool:
    """Return True if a comment node text is an inner Rust doc comment."""
    stripped = text.lstrip()
    if stripped.startswith("//!") and not stripped.startswith("////!"):
        return True
    if stripped.startswith("/*!") and not stripped.startswith("/*!*"):
        return True
    return False


def is_doc_attribute(text: str) -> bool:
    """Return True if an attribute node is `#[doc = ...]` or `#![doc = ...]`."""
    compact = "".join(text.split())
    return compact.startswith("#[doc=") or compact.startswith("#![doc=")


def is_test_attribute(text: str) -> bool:
    """Return True if an attribute node marks a test/bench function."""
    compact = "".join(text.split())
    return (
        compact == "#[test]"
        or compact.startswith("#[test(")
        or compact.endswith("::test]")
        or compact == "#[bench]"
    )


def get_preceding_metadata(src: bytes, node: tree_sitter.Node) -> tuple[bool, bool]:
    """Inspect preceding siblings of `node` for outer doc comments and #[test].

    Walks backwards across contiguous attributes and comments attached to `node`.
    """
    has_doc = False
    is_test = False
    prev = node.prev_sibling
    while prev is not None:
        ptype = prev.type
        text = node_text(src, prev)
        if ptype in ("line_comment", "block_comment"):
            if is_outer_doc_comment(text):
                has_doc = True
            elif is_inner_doc_comment(text):
                # Inner doc comment belongs to the enclosing scope, stop here.
                break
            prev = prev.prev_sibling
            continue
        if ptype == "attribute_item":
            if is_doc_attribute(text):
                has_doc = True
            if is_test_attribute(text):
                is_test = True
            prev = prev.prev_sibling
            continue
        break
    return has_doc, is_test


def has_inner_doc_in_children(src: bytes, container: tree_sitter.Node) -> bool:
    """Check if a file or declaration_list contains an inner doc comment (`//!` or `#![doc = ...]`)."""
    for child in container.children:
        if child.type in ("line_comment", "block_comment"):
            if is_inner_doc_comment(node_text(src, child)):
                return True
        elif child.type == "inner_attribute_item":
            if is_doc_attribute(node_text(src, child)):
                return True
        elif child.type in ("{", "}"):
            continue
        else:
            # Inner doc comments only appear at the top of a file/module body.
            break
    return False


def extract_visibility(src: bytes, node: tree_sitter.Node) -> str:
    """Extract Rust visibility modifier (`pub`, `pub(crate)`, etc., or `private`)."""
    for child in node.children:
        if child.type == "visibility_modifier":
            return " ".join(node_text(src, child).split())
    return "private"


def extract_name(src: bytes, node: tree_sitter.Node) -> str:
    """Extract the identifier/name of an AST item node."""
    name_node = node.child_by_field_name("name")
    if name_node is not None:
        return node_text(src, name_node).strip()
    for child in node.children:
        if child.type in ("identifier", "type_identifier"):
            return node_text(src, child).strip()
    return "<anonymous>"


def format_impl_context(src: bytes, impl_node: tree_sitter.Node) -> str:
    """Format an `impl_item` header (e.g., `impl Foo` or `impl Trait for Foo`)."""
    trait_node = impl_node.child_by_field_name("trait")
    type_node = impl_node.child_by_field_name("type")
    type_str = " ".join(node_text(src, type_node).split()) if type_node else "<unknown>"
    if trait_node is not None:
        trait_str = " ".join(node_text(src, trait_node).split())
        return f"impl {trait_str} for {type_str}"
    return f"impl {type_str}"


def format_trait_context(src: bytes, trait_node: tree_sitter.Node) -> str:
    """Format a `trait_item` context."""
    return f"trait {extract_name(src, trait_node)}"


def classify_file(rel_path: Path) -> tuple[str, str]:
    """Return `(crate_name, category)` for a repository-relative Rust file path."""
    parts = rel_path.parts
    crate = parts[1] if len(parts) >= 2 and parts[0] == "crates" else parts[0]
    if "tests" in parts:
        category = "tests"
    elif "examples" in parts:
        category = "examples"
    elif rel_path.name == "build.rs":
        category = "build"
    else:
        category = "src"
    return crate, category


def analyze_file(
    path: Path,
    repo_root: Path,
    parser: tree_sitter.Parser,
    include_fields: bool = False,
) -> list[AstItem]:
    """Parse a single Rust file and return all discovered AST items."""
    src = path.read_bytes()
    tree = parser.parse(src)
    rel_path = path.relative_to(repo_root)
    rel_str = rel_path.as_posix()
    crate, category = classify_file(rel_path)
    items: list[AstItem] = []

    # File-level module docstring (`//!` or `#![doc = ...]`)
    items.append(
        AstItem(
            file=rel_str,
            crate=crate,
            category=category,
            line=1,
            kind="module_doc",
            name=rel_path.stem if rel_path.name != "mod.rs" else rel_path.parent.name,
            visibility="pub" if rel_path.name in ("lib.rs", "main.rs") else "module",
            context="file",
            is_test=False,
            has_doc=has_inner_doc_in_children(src, tree.root_node),
        )
    )

    def walk(node: tree_sitter.Node, context_stack: list[str], in_test_mod: bool) -> None:
        for child in node.children:
            ctype = child.type

            if ctype in ITEM_NODE_TYPES:
                kind = ITEM_NODE_TYPES[ctype]
                has_doc, is_test_attr = get_preceding_metadata(src, child)
                vis = extract_visibility(src, child)
                name = extract_name(src, child)
                ctx = " :: ".join(context_stack) if context_stack else "top-level"
                is_test = in_test_mod or is_test_attr

                # Inline `mod foo { //! ... }` can be documented with inner doc comments too.
                if ctype == "mod_item" and not has_doc:
                    body = child.child_by_field_name("body")
                    if body is not None and has_inner_doc_in_children(src, body):
                        has_doc = True

                items.append(
                    AstItem(
                        file=rel_str,
                        crate=crate,
                        category=category,
                        line=child.start_point.row + 1,
                        kind=kind,
                        name=name,
                        visibility=vis,
                        context=ctx,
                        is_test=is_test,
                        has_doc=has_doc,
                    )
                )

                # Recurse into nested bodies
                body = child.child_by_field_name("body")
                if body is not None:
                    if ctype == "mod_item":
                        mod_is_test = in_test_mod or name == "tests"
                        walk(body, [*context_stack, f"mod {name}"], mod_is_test)
                    elif ctype == "trait_item":
                        walk(body, [*context_stack, format_trait_context(src, child)], in_test_mod)
                    elif ctype in ("struct_item", "union_item") and include_fields:
                        walk(body, [*context_stack, f"{kind} {name}"], in_test_mod)
                    elif ctype == "enum_item" and include_fields:
                        walk(body, [*context_stack, f"enum {name}"], in_test_mod)
                    elif ctype == "function_item":
                        # Check for nested items inside function bodies if any
                        walk(body, [*context_stack, f"fn {name}"], is_test)

            elif ctype == "impl_item":
                impl_ctx = format_impl_context(src, child)
                body = child.child_by_field_name("body")
                if body is not None:
                    walk(body, [*context_stack, impl_ctx], in_test_mod)

            elif ctype == "foreign_mod_item":
                body = child.child_by_field_name("body")
                if body is not None:
                    walk(body, [*context_stack, "extern"], in_test_mod)

            elif include_fields and ctype in FIELD_NODE_TYPES:
                kind = FIELD_NODE_TYPES[ctype]
                has_doc, _ = get_preceding_metadata(src, child)
                vis = extract_visibility(src, child) if ctype == "field_declaration" else "pub"
                name = extract_name(src, child)
                ctx = " :: ".join(context_stack) if context_stack else "top-level"
                items.append(
                    AstItem(
                        file=rel_str,
                        crate=crate,
                        category=category,
                        line=child.start_point.row + 1,
                        kind=kind,
                        name=name,
                        visibility=vis,
                        context=ctx,
                        is_test=in_test_mod,
                        has_doc=has_doc,
                    )
                )

    walk(tree.root_node, [], category == "tests")
    return items


def iter_rust_files(root: Path) -> Iterable[Path]:
    """Yield all `.rs` files under `root`, excluding `target/` and `.git/`."""
    for path in sorted(root.rglob("*.rs")):
        if any(part in ("target", ".git", "inspiration-code") for part in path.parts):
            continue
        yield path


def render_markdown(items: list[AstItem], total_files: int, include_fields: bool) -> str:
    """Render a structured Markdown report of missing docstrings."""
    missing = [item for item in items if not item.has_doc]
    documented = [item for item in items if item.has_doc]

    lines: list[str] = []
    lines.append("# Rust AST Docstring Coverage Report")
    lines.append("")
    lines.append(f"- **Files scanned:** {total_files}")
    lines.append(f"- **Include struct fields & enum variants:** {'Yes' if include_fields else 'No'}")
    lines.append(f"- **Total AST items:** {len(items)}")
    lines.append(f"- **Documented:** {len(documented)} ({(len(documented) / len(items) * 100):.1f}%)" if items else "- **Documented:** 0")
    lines.append(f"- **Missing docstrings:** {len(missing)} ({(len(missing) / len(items) * 100):.1f}%)" if items else "- **Missing docstrings:** 0")
    lines.append("")

    # Summary by crate
    lines.append("## Summary by Crate")
    lines.append("")
    lines.append("| Crate | Total Items | Documented | Missing | Coverage |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    by_crate: dict[str, list[AstItem]] = defaultdict(list)
    for item in items:
        by_crate[item.crate].append(item)
    for crate in sorted(by_crate):
        c_items = by_crate[crate]
        c_doc = sum(1 for i in c_items if i.has_doc)
        c_miss = len(c_items) - c_doc
        pct = (c_doc / len(c_items) * 100) if c_items else 100.0
        lines.append(f"| `{crate}` | {len(c_items)} | {c_doc} | {c_miss} | {pct:.1f}% |")
    lines.append("")

    # Summary by category
    lines.append("## Summary by Category")
    lines.append("")
    lines.append("| Category | Total Items | Documented | Missing |")
    lines.append("| --- | ---: | ---: | ---: |")
    by_cat: dict[str, list[AstItem]] = defaultdict(list)
    for item in items:
        by_cat[item.category].append(item)
    for cat in sorted(by_cat):
        c_items = by_cat[cat]
        c_doc = sum(1 for i in c_items if i.has_doc)
        c_miss = len(c_items) - c_doc
        lines.append(f"| `{cat}` | {len(c_items)} | {c_doc} | {c_miss} |")
    lines.append("")

    # Summary by kind (missing)
    lines.append("## Missing Docstrings by Item Kind")
    lines.append("")
    lines.append("| Kind | Missing | `pub` Missing | Non-`pub` Missing |")
    lines.append("| --- | ---: | ---: | ---: |")
    by_kind: dict[str, list[AstItem]] = defaultdict(list)
    for item in missing:
        by_kind[item.kind].append(item)
    for kind in sorted(by_kind, key=lambda k: (-len(by_kind[k]), k)):
        k_items = by_kind[kind]
        pub_cnt = sum(1 for i in k_items if i.visibility.startswith("pub"))
        priv_cnt = len(k_items) - pub_cnt
        lines.append(f"| `{kind}` | {len(k_items)} | {pub_cnt} | {priv_cnt} |")
    lines.append("")

    # Detailed per-file missing list
    lines.append("## Missing Docstrings by File")
    lines.append("")
    by_file: dict[str, list[AstItem]] = defaultdict(list)
    for item in missing:
        by_file[item.file].append(item)

    if not by_file:
        lines.append("All scanned items have docstrings!")
    else:
        for file_path in sorted(by_file):
            f_items = by_file[file_path]
            lines.append(f"### `{file_path}` ({len(f_items)} missing)")
            lines.append("")
            lines.append("| Line | Kind | Visibility | Name | Context |")
            lines.append("| ---: | --- | --- | --- | --- |")
            for item in sorted(f_items, key=lambda i: (i.line, i.kind, i.name)):
                ctx = item.context.replace("|", "\\|")
                lines.append(f"| {item.line} | `{item.kind}` | `{item.visibility}` | `{item.name}` | `{ctx}` |")
            lines.append("")

    return "\n".join(lines)


def main() -> None:
    """CLI entry point for the Rust AST docstring analyzer."""
    argp = argparse.ArgumentParser(description="Analyze Rust AST for missing docstrings.")
    argp.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root directory (default: parent of helper/).",
    )
    argp.add_argument(
        "--include-fields",
        action="store_true",
        help="Also check struct fields and enum variants for docstrings.",
    )
    argp.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Output format (default: markdown).",
    )
    argp.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output file path. Prints to stdout if omitted.",
    )
    args = argp.parse_args()

    repo_root = args.root.resolve()
    rust_language = tree_sitter.Language(tree_sitter_rust.language())
    parser = tree_sitter.Parser(rust_language)
    files = list(iter_rust_files(repo_root))
    all_items: list[AstItem] = []
    for f in files:
        all_items.extend(analyze_file(f, repo_root, parser, include_fields=args.include_fields))

    if args.format == "json":
        payload = {
            "total_files": len(files),
            "total_items": len(all_items),
            "missing_count": sum(1 for i in all_items if not i.has_doc),
            "items": [asdict(i) for i in all_items if not i.has_doc],
        }
        rendered = json.dumps(payload, indent=2)
    else:
        rendered = render_markdown(all_items, len(files), args.include_fields)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
        print(f"Wrote report to {args.output} ({len(all_items)} items across {len(files)} files)")
    else:
        print(rendered)


if __name__ == "__main__":
    main()
