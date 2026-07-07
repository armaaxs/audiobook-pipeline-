# EPUB to Multi-Character Audiobook Pipeline

Python CLI for turning an EPUB into chapter-level MP3 audiobook files with:

- story-only EPUB extraction
- strict JSON-schema segmentation through OpenRouter
- DeepInfra MiMo voice design, custom voice cloning, and TTS
- resumable JSON manifests between every pipeline step

## Setup

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e ".[dev]"
```

Set provider credentials:

```bash
export OPENROUTER_API_KEY="..."
export DEEPINFRA_TOKEN="..."
```

## Run

```bash
audiobook-pipeline run book.epub --out output/book-name
```

TTS rendering is parallelized across all chapters. The default is 3 concurrent DeepInfra
requests because the provider can reject higher bursts; raise it only if your account tolerates it:

```bash
audiobook-pipeline run book.epub --out output/book-name --tts-workers 6
```

If `--out` is omitted, the default is `output/<input EPUB filename without extension>`:

```bash
audiobook-pipeline run frankenstein.epub
# writes to output/frankenstein
```

Useful dry-run modes:

```bash
audiobook-pipeline extract book.epub --out output/book-name
audiobook-pipeline cast book.epub --out output/book-name
audiobook-pipeline segment book.epub --out output/book-name
audiobook-pipeline segment book.epub --out output/book-name --stream-output
audiobook-pipeline schema cast
audiobook-pipeline schema segmentation
```

In staged mode, run `cast` and review `manifests/book.cast.json` before `segment`; `segment`
requires the saved cast instead of silently creating one.

`cast` writes two cast files: `manifests/book.cast.generated.json` is the first-pass cast from
the normal OpenRouter model, and `manifests/book.cast.json` is the DeepSeek V4 Pro verified cast
used by all later stages. Override the verifier only if needed:

```bash
audiobook-pipeline cast book.epub --out output/book-name --cast-verifier-model deepseek/deepseek-v4-pro
```

Review and edit speaker mappings before paying for TTS:

```bash
audiobook-pipeline review-segmentation --out output/book-name
audiobook-pipeline review-segmentation --out output/book-name --show-segments
audiobook-pipeline review-segmentation --out output/book-name --merge lizzy=elizabeth
audiobook-pipeline review-segmentation --out output/book-name --alias elizabeth=Lizzy
audiobook-pipeline review-segmentation --out output/book-name --set-voice narrator="Warm, intimate narrator voice."
```

After review, continue stage by stage. Each command reads the reviewed manifests from `--out`,
writes the next manifest or artifact set, and can be inspected before continuing:

```bash
audiobook-pipeline voices --out output/book-name
audiobook-pipeline plan-render --out output/book-name
audiobook-pipeline render --out output/book-name --tts-workers 3
audiobook-pipeline stitch --out output/book-name
```

`voices` creates `manifests/book.voices.json` plus cloned voice IDs, `plan-render` writes
`<chapter>.render-plan.json`, `render` creates clips under `clips/`, and `stitch` creates final
chapter MP3s under `audio/`. If a prerequisite manifest is missing, the command fails instead of
silently running an earlier stage.

The LLM-facing segmentation schema is atomized. Python owns the exact EPUB text and writes
`<chapter>.atoms.json`; OpenRouter only returns atom-to-speaker assignments:

```json
{
  "assignments": [
    {
      "atom_id": "a00088",
      "speaker": "Narrator",
      "unknown": true
    },
    {
      "atom_id": "a00089",
      "speaker": "Victor Frankenstein"
    }
  ]
}
```

The book-wide cast lives in `manifests/book.cast.json` and contains exactly one voice description
per canonical character. Voice descriptions should describe how the character sounds, not summarize
their plot role. The pipeline converts atom assignments into internal segmentation manifests using
source atom text only, then merges consecutive atoms by the same speaker before TTS.

The pipeline writes reproducible manifests under `manifests/`, raw chapter text under
`chapters/`, generated voice samples under `voices/`, rendered clips under `clips/`, and final
chapter MP3s under `audio/`.

Final TTS requests ask DeepInfra for `output_format: "mp3"` directly. The local MP3 encoder remains
as a fallback for older cached WAV clips.

## Notes

Non-story EPUB sections such as indexes, imprints, copyright pages, title pages, table of contents,
cover pages, navigation documents, acknowledgements, dedications, and about-the-author pages are
discarded by default before LLM or TTS calls. Prologues, epilogues, and numbered or titled story
chapters are retained.
