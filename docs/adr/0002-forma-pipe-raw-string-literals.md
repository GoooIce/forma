---
status: accepted
---

# Forma-Pipe String Literals Are Raw (No Backslash Escapes)

`Forma-Pipe` string literals (`"..."` and `'...'`) are raw: backslashes inside quotes are preserved verbatim rather than interpreted as escape sequences. Backslash line continuation outside strings supports both Unix (`\\\n`) and Windows (`\\\r\n`) line endings, and cross-platform docs recommend forward slashes (`/`) for file paths while keeping `grammar/forma_pipe.gbnf` aligned with the lexer.

## Considered Options

- **Standard C/Python backslash escaping (`\\`, `\"`, `\'`, `\n`, `\t`)**: Rejected because unescaped Windows paths pasted by users or tools (such as `load("C:\temp\part.obj")`) would silently corrupt `\t` or `\n` into control characters, and adding escape grammar rules complicates both the lexer and constrained-decoding GBNF.

## Consequences

- Future contributors must not "fix" the lexer in `crates/forma-lang/src/pipeline.rs` by adding backslash escape decoding, as that is a breaking language change for raw Windows paths.
- Tests and host code generating `Forma-Pipe` scripts (such as `load(...)` tests) must not format OS paths with Rust `{:?}` or JSON escaping, which doubles backslashes into literal `\\` characters.
- String literals cannot contain their own delimiter quote character; use single quotes to wrap double quotes or vice versa.
