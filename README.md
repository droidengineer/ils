# `ils`

An `ls`-inspired command-line tool written in Rust that inspects image files, classifies their visual type, generates concise descriptions, and lets you filter, search, and sort results in the terminal.

## Features

- **Familiar `ls` ergonomics:** List files or directories, recurse with `-R`, view detailed rows with `-l`, sort with `-s` / `-r`, and pipe cleanly to `jq`, `xargs`, or `fzf` when stdout is not a TTY.
- **Structured vision output:** Classifies images into a fixed taxonomy (`photo`, `screenshot`, `ui`, `diagram`, `chart`, `document`, `receipt`, `meme`, `artwork`, `icon_or_logo`, `other`), generates a short summary, extracts tags, and flags readable text (`has_text` + `ocr_excerpt`).
- **Query filtering:** Filter by visual `--type`, `--tag`, or `--query` expressions (`type:`, `tag:`, `ocr:`, `has:text`, or free-text terms).
- **Content-addressed caching:** Caches model classifications by `CACHE_SCHEMA_VERSION`, detail level, and SHA-256 image hash so renames, copies, and repeated scans are fast.
- **Bounded concurrency & retries:** Uses a Tokio `Semaphore` and `JoinSet` with `--concurrency` limits and exponential backoff with jitter on `429`, `5xx`, and transient network errors.
- **Dry-run mode:** Preview target files, dimensions, sizes, and cache hits/misses with `--dry-run` before spending API calls.

## Prerequisites & Environment Variables

- Rust toolchain (`cargo` and `rustc` with 2024 edition support)
- A vision-capable OpenAI-compatible Chat Completions API endpoint

| Variable | Required | Default | Description |
| :--- | :--- | :--- | :--- |
| `OPENAI_API_KEY` | Yes | — | Bearer token for the vision model API |
| `ILS_VISION_ENDPOINT` | No | `https://api.openai.com/v1/chat/completions` | Chat Completions endpoint URL |
| `ILS_VISION_MODEL` | No | `gpt-4o-mini` | Vision model identifier |

## Building & Installation

```bash
cargo build --release
# Optional: copy binary onto your PATH
cp target/release/ils ~/.local/bin/
```

## Usage

```bash
export OPENAI_API_KEY="sk-..."

# Basic listing of current directory
ils

# Detailed listing (-l), recursive (-R), sorted by size (-s size) in reverse (-r)
ils -l -R -s size -r ./assets

# Preview files and cache status without calling the vision API
ils --dry-run -R ~/Pictures

# Filter by visual type and query expression
ils -l -T receipt,document -q "has:text total" ~/Downloads

# High-detail vision pass for dense charts or receipts, bypassing cache
ils -l --high-detail --no-cache -T chart ./reports

# Output JSON or pipe matching file paths to another command
ils -T meme --paths-only | xargs rm
ils -j ./screenshots | jq '.[].summary'
```

## CLI Options

| Flag | Short | Default | Description |
| :--- | :--- | :--- | :--- |
| `[PATH]...` | | `.` | Image files or directories to inspect |
| `--long` | `-l` | `false` | Show type, dimensions, file size, summary, and path |
| `--recursive` | `-R` | `false` | Recurse into subdirectories |
| `--type <LIST>` | `-T` | | Comma-separated visual types to include |
| `--tag <LIST>` | `-g` | | Comma-separated tags to match (any match) |
| `--query <EXPR>` | `-q` | | Search query (`type:`, `tag:`, `ocr:`, `has:text`, or keywords) |
| `--sort <KEY>` | `-s` | `name` | Sort by `name`, `type`, `size`, `dims`, `confidence`, or `mtime` |
| `--reverse` | `-r` | `false` | Reverse sort order |
| `--high-detail` | | `false` | Request high-detail image analysis instead of low-detail |
| `--concurrency <N>` | `-c` | `6` | Maximum concurrent vision API requests |
| `--dry-run` | | `false` | List candidate files and cache hit/miss status without API calls |
| `--no-cache` | | `false` | Bypass local cache and re-run vision classification |
| `--paths-only` | | `false` | Print matching file paths only (one per line) |
| `--json` | `-j` | `false` | Print matching entries as a pretty-printed JSON array |

## Exit Codes

- `0`: One or more matching images were processed (or `--dry-run` succeeded on non-empty input).
- `1`: No supported images found or no entries matched the active filters.
- `2` / non-zero error: Invalid CLI arguments or runtime/I/O/API failure.