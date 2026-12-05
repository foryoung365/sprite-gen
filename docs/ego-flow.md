# Google Flow provider (`ego-flow`)

Optional backend that routes images and clips to Google Flow through the local `ego-flow` CLI and the signed-in
`ego-lite` (`ego-browser`) session. Higgsfield remains this fork's default; `ego-flow` runs only when selected via
`--provider ego-flow`, `SPRITE_GEN_DEFAULT_PROVIDER=ego-flow`, `SPRITE_GEN_VIDEO_PROVIDER=ego-flow`, or the guided
workflow / curation selector.

| Verb | `ego-flow` model / mode | Notes |
|---|---|---|
| `gen`, `logo`, reroll and in-betweens in curation | `nano-2.1` (`--model nano-pro` / `nano-2-lite`, or `SPRITE_GEN_EGO_FLOW_IMAGE_MODEL`) | Chroma transparency only (`--alpha-mode chroma`); no native alpha |
| `gen-set` | Same image models, executed in parallel via `ego-flow batch` per stage | Shares one Flow project across the stage; reuses valid rows and isolates failures |
| `video` | `omni-1.2` (`--model omni-1.1` / `veo-lite` / `veo-fast` / `veo-quality`, or `SPRITE_GEN_EGO_FLOW_VIDEO_MODEL`) | Supports single start frame, first+last frames, and R2V `--reference` (up to 7 on Omni, 3 on Veo Lite/Fast) |
| `video-set` | Same video models, filming pending clips together via `ego-flow batch` | Shares one Flow project across the batch, then runs local `video-frames` and `video-loop` |
| facing checks, a logo's text read | Claude subscription (`claude` signed in) | Same vision path as Higgsfield |

`sound`, `video-extend`, `video-edit`, and `video-resume` are not provided by `ego-flow`.

## Setup

1. Install Node.js 22+ and `ego-browser` (`ego-lite`), and sign in to Google Flow inside `ego-lite`.
2. Ensure `ego-flow` is available via one of:
   - `SPRITE_GEN_EGO_FLOW_BIN` (explicit CLI path or `.mjs` entry point, checked first),
   - `ego-flow` on `PATH`, or
   - the sibling checkout `../ego-flow/bin/ego-flow.mjs` next to `sprite-gen`.
3. Optional environment variables:
   - `SPRITE_GEN_EGO_FLOW_PROJECT_ID` or `EGO_FLOW_PROJECT_ID`: reuse a fixed Flow project UUID. When unset (and not configured in `~/.config/ego-flow/config.json`), `ego-flow` automatically creates a new Flow project per run or batch.
   - `SPRITE_GEN_EGO_FLOW_IMAGE_MODEL` / `SPRITE_GEN_EGO_FLOW_VIDEO_MODEL`: override default image/video models for batch verbs (`gen-set`, `video-set`).
   - `SPRITE_GEN_EGO_FLOW_SPACE_ID` / `SPRITE_GEN_EGO_FLOW_SPACE_NAME` / `SPRITE_GEN_EGO_FLOW_KEEP_SPACE=1`: control the `ego-lite` TaskSpace.

`sprite-gen workflow` checks local CLI and `ego-browser` availability without launching the browser.

## Images

- Default model: `nano-2.1` (aliases `nano2`, `beluga`). Other models: `nano-pro` (`pro`), `nano-2-lite` (`lite`).
- Transparency strategy is `chroma` (Google Flow returns opaque images); `--alpha-mode native` is refused before anything runs.
- `--quality`: `low`, `medium`, `high` map to `--thinking` on `nano-2.1` (`auto` uses `low`). `xhigh`, `max`, or passing `--quality` to `nano-pro` / `nano-2-lite` is refused.
- `--resolution`: refused (Flow image models do not expose output-size tiers).
- `--aspect-ratio`: accepts `16:9`, `4:3`, `1:1`, `3:4`, `9:16`. When omitted, matches the nearest supported ratio to the last `--ref` image (such as a row layout guide) or falls back to `1:1`.
- Up to 10 `--ref` images are accepted.

## Clips

- Default model: `omni-1.2` (`Omni 1.2 Flash`). Grok model names (`grok-imagine-video*`) are ignored so `video` / `video-set` defaults work seamlessly with `--provider ego-flow`.
- Modes:
  - Start frame (`--image`) or pinned first+last frames (`--image` + `--last-frame`). `--last-frame` without `--image` is refused.
  - Reference-to-video (`--reference` x1..7 on Omni, x1..3 on `veo-lite`/`veo-fast`, disallowed on `veo-quality`). Combining `--reference` with `--image` or `--last-frame` is refused.
- Duration:
  - `omni-1.2`: 3–15 s (capped at 10 s with `--last-frame`).
  - `omni-1.1`: 4, 6, 8, or 10 s.
  - `veo-lite` / `veo-fast` / `veo-quality`: 4, 6, or 8 s.
  - Requests below the model's minimum (such as `video-set` attack's 2 s default) are raised to the model minimum with a stderr notice; out-of-range values are refused.
- Resolution: `720p` or `360p` on Omni models (`480p` and `1080p` are refused). Veo models omit the resolution flag at the `720p` default and refuse explicit overrides.
- Aspect ratio: accepts `16:9`, `4:3`, `1:1`, `3:4`, `9:16`. When omitted, matches the nearest supported ratio to `--image` (or the first `--reference`), falling back to `16:9`.
- First-frame framing guard runs automatically after downloading clips with a start frame and records `extra.framing_guard`.

## Concurrency & safety

- `gen-set --provider ego-flow` and `video-set --provider ego-flow` submit pending items in one `ego-flow batch` call without forcing a new Flow project per directory, letting `ego-flow` reuse its configured or cached default Flow project and slot-bound persistent tabs (`ego-flow-slot-0`, `ego-flow-slot-1`).
- To reduce Google Flow rate-limit / `UNUSUAL_ACTIVITY` risk, `ego-flow` batches default to `--concurrency 2` and `--start-gap 10` (`stagger_ms=10000`, with ±20% / 8–12s jitter inside `ego-flow`) when not explicitly overridden.
- Standalone `gen` / `video` invocations acquire a POSIX lock file, and `ego-flow` itself enforces cross-process slot pooling, persistent tab reuse, and submit-gate coordination across concurrent agents.
- Submitted jobs that fail or time out are never automatically resubmitted; reports and error messages preserve `projectId`, `spaceId`, `workflowId`, and `mediaId` for inspection in Google Flow.
