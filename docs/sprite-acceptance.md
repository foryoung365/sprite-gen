# Sprite acceptance — sprite-gen reference

> Owns: deterministic acceptance of finished frame sequences (`inspect-sprite`, `inspect-action-colors`, `inspect-lineup`), what each check measures, its verdict and how a project feeds in its own data · Index: [docs/README.md](README.md)

Run these checks before a sequence is delivered, whatever engine or project it is for. They read finished frames and never change them. `inspect-motion` ([asset-tools](asset-tools.md#motion-and-contact-evidence)) measures timing and contact evidence; these commands turn measurements into verdicts.

**Watch the sequence play before delivery.** Resolve structural faults before delivery. Duplicate props, stray effects, and whether a tall KO pose looks disabled need review in continuous playback.

## Automatic video QA

`video-loop` and `video-set` run `inspect-sprite` after each successful character strip export by default (`--qa on`). They save `<name>.qa.json` and contact sheets in `qa-evidence/` beside the strip. The loop report (`<name>.loop.report.json` by default, or `loop.report.json` inside a set item) records the verdict under `qa`. Evidence paths are relative to the QA report. The set lists item verdicts under `qa_summary` in `set.report.json`, includes check IDs and retake suggestions in `warnings`, and surfaces failures and warnings in `table.md`.

Pass `--qa-config PATH` for project thresholds, body plan, reference height, or internal transparency exemptions. `--qa off` skips the check. Lifetime effects also skip it. By default a QA warning or failure is reported on stderr and the export completes. Use `--qa-strict` to exit with code 2 on QA failure after all exports and reports have been written. For a set this happens after processing every item. If cycle alignment rebuilds a strip, the automatic evidence still shows the original cut. To check the rebuilt cells, run `inspect-sprite` on the aligned strip with the same project configuration and view and facing settings.

## Commands

```bash
# A sprite-gen asset: a loop strip sidecar, sprite-gen-asset, atlas manifest or set sheet. Every state unless --state.
$SPRITE_GEN_ROOT/.venv/bin/sprite-gen inspect-sprite --source walk.strip.json --out qa/walk.json --evidence-dir qa/walk

# An engine atlas and its metadata
$SPRITE_GEN_ROOT/.venv/bin/sprite-gen inspect-sprite --image hero.png --metadata visuals.json --unit hero \
  --action move --reference-height 310 --config acceptance.json --out qa/hero-move.json --evidence-dir qa/hero

# The same material colour in every action of one unit
$SPRITE_GEN_ROOT/.venv/bin/sprite-gen inspect-action-colors colors.json --out qa/colors.json --evidence-dir qa/colors

# Units side by side, in colour and as black silhouettes
$SPRITE_GEN_ROOT/.venv/bin/sprite-gen inspect-lineup lineup.json --out qa/lineup.json --evidence-dir qa/lineup
```

The exit code is `0` for a pass, `1` for warnings with no failure, and `2` for a failure or an input error. Deliver only on `0`. On `1`, add evidence or rework the asset and run the check again. Without `--out` the JSON report goes to stdout. An input error still writes a report with `status: "fail"` and `error`.

## Inputs for `inspect-sprite`

There are three entry points.

| Entry | Reads |
|---|---|
| `--source DESCRIPTOR [--state S]` | Any descriptor `load_asset_states` reads. Frame durations, the anchor, `loop` and `hold_last` come from sprite-gen's own metadata. |
| `--image PNG --metadata JSON [--unit U] [--action A]` | An engine atlas with metadata in one of three shapes, below. |
| `--request JSON` | One object holding `path`, `metadata` (an object or a path), `unit`, `action` and every option below. For a project wrapper. |

The metadata shapes for `--image`:

- **Single action**: `{"cell": [w, h], "action": "move", "frames": 6, "row": 0, "columns": 6, "anchor": [x, y], "fps": 12}`. Use `durations` (seconds per frame) in place of `fps` for uneven timing. `loop`, `hold_last`, `kind`, `body_plan`, `view`, `facing` and `foot_boxes` are optional.
- **Several actions on one sheet**: `{"cell": ..., "anchor": ..., "columns": ..., "animations": {"move": {"row": 0, "frames": 6, "fps": 12}, ...}}`. Each action's entry overrides the top level.
- **Engine units**: `{"animations": {...}, "units": {"hero": {"body_plan": ..., "view": ..., "facing": ..., "foot_boxes": ..., "animations": {"move": {"atlas": "res://sprites/hero_move.png", "cell": ..., "anchor": ..., "row": 0, ...}}}}}`. A unit's action entry overrides the shared one. One with its own `atlas` is read from that file, at `row` 0 unless it names another.

A `res://` path resolves against `--res-root`. Without it, the nearest folder above the metadata file that holds a `project.godot` is used, and with neither the run stops with an input error.

### Project configuration

`--config` holds what belongs to the project, not to sprite-gen. Command-line flags win over the config, the config wins over the metadata, and the metadata wins over the defaults.

```json
{
  "thresholds": {"sprite_ground_line_anchor_offset_px": 3},
  "reference_height": {"default": 310, "attack": 308},
  "default_anchor": {"ratio": [0.5, 0.9453125]},
  "kinds": {"slash_combo": "attack"},
  "body_plan": "biped",
  "res_root": "../game",
  "internal_transparency_exemptions": {
    "hit": [{"frame": 12, "box": [31, 282, 84, 354], "reason": "smoke from the exhaust on the left"}]
  }
}
```

- `reference_height` is the standing height in visible pixels at this cell's scale, as one number or a map by action with an optional `"default"`. Without one, the first frame of the same source's `idle` is used, or else this action's first frame. The report names the choice in `source.reference_height_source`.
- `default_anchor` is used only when the metadata gives no anchor: `[x, y]` in pixels, or `{"ratio": [rx, ry]}` of the cell. Without either, the anchor is the bottom centre of the cell, sprite-gen's own convention.
- `kinds` maps an action name to the rules it is judged by: `idle`, `move`, `attack`, `hit`, `ko`, `victory` or `other`. Without an entry, the metadata's `kind` is used, then the name. `idle` and names starting `idle` are idle. `move`, `walk`, `run`, `frontwalk`, `45_frontwalk` and names containing `walk` or `run` are move. Names starting `attack` are attack. `ko`, `death`, `fall`, `die` and `defeat` are ko. `hit` and `hurt` are hit. `victory` is victory. Anything else is `other`, which runs the frame-level checks only.
- `hold_last` (in metadata) says a single play holds its last frame. It defaults to true for actions read from an engine units file and false otherwise.
- `body_plan` is one of `biped` (default), `quadruped`, `legless`, `wheeled`, `tracked`, `flying`, `hovering` or `stationary`. Only a biped's feet are read, and `flying` and `hovering` skip the ground line.
- `foot_boxes` (`{"left": [x, y, w, h], "right": [...]}` in cell pixels) isolates each foot when the legs overlap or cross in side view.

### Thresholds

Every threshold has a default, and the report lists the values in force under `thresholds`. Override them in the config's `thresholds`, or pass a file with `--thresholds`. Values can be plain numbers or `{"value": ..., "basis": "..."}`, so a project can pass its own calibrated threshold file unchanged. Keys sprite-gen does not know are listed in `ignored_threshold_keys` and otherwise ignored.

The ground line is the anchor's y minus `sprite_ground_line_anchor_offset_px`, which defaults to `0` because a sprite-gen anchor is the sole point. An engine whose anchor sits below the soles sets its own offset.

## What `inspect-sprite` checks

Each check has an `id`, a `status`, a `category` (`structural` or `motion`), the `action` and its `metrics`. Frame indices in the report count from 0, and the evidence sheet labels frames from 01.

| Check | Runs on | Verdict |
|---|---|---|
| `sprite.frames` · structural | every action | Fail when a frame is empty. Cells, rows, columns, durations and the anchor must be valid and inside the image, or the run stops with an input error. |
| `sprite.bounds` · structural | every action | Fail when a pixel with alpha ≥ `sprite_bounds_alpha_min` (16) touches a checked cell edge. Warn when the visible box comes closer than `sprite_min_margin_px` (4) to a checked edge. Each frame's four margins are reported. A floor-cropped `video-loop` strip read through `--source` may touch the bottom edge (`bottom_flush: true`). Engine and direction atlases, lifetime effects, and a strip with an off-bottom anchor still check all four edges. |
| `sprite.alpha_fringe` · structural | every action | Fail when partial alpha covers more than 18% of a frame's visible pixels, or when more than 0.5% of them is soft fringe beyond a 2 px neighbourhood of solid pixels. |
| `sprite.internal_transparency` · structural | every action | Holes and translucent patches inside the body. The silhouette is alpha ≥ 16 with its enclosed areas filled. Pixels more than 3 px from the outside background with alpha < 245 are counted, enclosed fully transparent holes included. Warn at 0.10% of the cell area, fail at 0.50%. Each frame reports its area, share, box (inclusive), deepest point and depth, fully and partly transparent counts, and the readings before exemptions as `raw_*`. |
| `sprite.color_key` · structural | every action | Fail on any visible near-pure green or magenta key pixel (a key channel ≥ 235, the others ≤ 28). |
| `sprite.height` · motion | every action | Each frame's visible height within ±5% of the reference. An attack checks this only on its first and last frames and needs its middle frames at 80% or more. A KO checks its first frame. |
| `sprite.height_span` · motion | idle, move | Tallest minus shortest frame at most 2% of the reference for an idle, 8% for a move. |
| `sprite.gait` · motion | move, biped | The two feet are tracked through the loop, or read inside `foot_boxes`. Touchdowns must alternate left and right. Each foot carries between 35% and 65% of the support time, every frame is readable, the loop is cyclic, and in a back view the same foot never steps twice. Support, transition and airborne frames are listed with each foot's lift, ground offset and sole width. |
| `sprite.ground_baseline` · motion | idle, move, attack, hit, victory (not flying or hovering) | A standing pose's lowest pixel within 3 px of the ground line. A move's support frames warn between 3 and 5 px off and fail beyond 5 px. |
| `sprite.body_bob` · motion | idle, move | The upper body must rise and fall: at least 1% of the reference height for an idle, and 0.5% (at least 1 px) for a move. A move's left and right half-steps must bob within 25% of each other. A missed requirement warns for `legless`, `tracked`, `wheeled` and `stationary` bodies, with the plan recorded in `relaxed_for_body_plan`. |
| `sprite.repeated_frames` · structural | every action | Two near-identical frames in a row (mean luma change ≤ 0.75 of 255) warn, and three in a row fail. A held last frame of a single play is allowed. |
| `sprite.stillness` · motion | every action | Fail when the sequence barely moves: a typical frame-to-frame change below 0.75 luma. |
| `sprite.loop_seam` · structural | loops | Fail when the step from the last frame back to the first is a jump. |
| `sprite.frame_jump` · structural | loops | A step inside the loop that changes the picture at least twice as much as the typical step and 1.3 times as much as any other step is a jump. It fails when the whole-box change is at least `sprite_frame_jump_min_delta` (2.0 luma), and warns below that. Single plays record jumps and pass, since a strike changes the picture at once. |
| `sprite.attack_extension` · motion | attack | The furthest-reaching frame must reach at least 10% of the reference height beyond the first and last frames, and at least 2% beyond any other frame: a clear impact frame. Set `facing: left` for an attack drawn facing left. |
| `sprite.ko_terminal` · structural | ko | A looping or unsettled KO fails. Once settled, a final height at most 60% of the initial height passes, and over 60% through 80% warns. Above 80%, `biped` and `quadruped` fail. `legless`, `tracked`, `wheeled`, `flying`, `hovering` and `stationary` warn and record the plan in `height_relaxed_for_body_plan`. Watch a warned KO to confirm the body appears disabled. |

### Internal transparency exemptions

Smoke, glass or a real mechanical opening, checked frame by frame, can be exempted in the action's metadata, a unit's action entry or the config. Each exemption names one frame, one box smaller than half the cell (in cell pixels, right and bottom exclusive) and a reason. The report keeps the pixels each exemption removed and the readings before it. Use the smallest box that was checked, and check it again when the atlas changes.

```json
{"internal_transparency_exemptions": [{"frame": 12, "box": [31, 282, 84, 354], "reason": "smoke from the exhaust on the left"}]}
```

## `inspect-action-colors`

This check compares one unit's materials, such as armour, a crown or a shoulder plate, across its actions. Each action has a single-channel label PNG the size of its atlas, painted over the same material in every frame's pose. Reuse the same labels before and after a colour fix.

```json
{
  "unit": "hero",
  "reference": "idle",
  "parts": {"crown": 1, "breastplate": 2, "shoulder": 3},
  "actions": {
    "idle": {"path": "hero_idle.png", "mask": "masks/hero_idle.png", "cell": [384, 384], "frames": 16},
    "move": {"path": "hero_move.png", "mask": "masks/hero_move.png", "cell": [416, 384], "frames": 12, "row": 0}
  }
}
```

`parts` maps each part to its label value, and label 0 is ignored. `reference` names the action whose frames, pooled, are the reference colour. It can instead be fixed sRGB colours from a model sheet, `{"crown": [187, 191, 200], ...}`. Paths are relative to the manifest, absolute, or `res://` with `--res-root`. A sprite-gen strip PNG works as an atlas with one row.

Only labelled pixels with alpha ≥ 245 are sampled. Each part's sRGB mean becomes CIELAB (D65) and is compared with the reference by CIEDE2000. Above 4 warns, and a part with no samples fails. Every frame reports each part's sample count, mean, ΔE00 and ΔE76. The check id is `sprite.action_colors`.

## `inspect-lineup`

`{"items": [{"path": "hero.png", "label": "hero", "cell": [384, 384], "row": 0, "frame": 0}, ...]}`. Each item is a whole image, one cell of an atlas (`cell`, `row`, `frame`, counting from 0), or a `crop` box `[left, top, right, bottom]` (right and bottom exclusive) taken from a model sheet. Every figure is cut to its visible box and scaled to a common height of 128 px. Each pair is then compared by silhouette overlap, row-width profile, upper, middle and lower bands, proportional overlap for wide bodies, Hu moments, palette, and same-coloured parts in the same place.

A pair whose silhouettes overlap by IoU ≥ 0.90 fails, the same body redrawn. Warnings name their reason in `similarity_reasons`: `silhouette_overlap` (IoU ≥ 0.72), `upper_section_overlap`, `middle_section_overlap`, `lower_section_overlap`, `wide_low_profile_overlap`, `shape_and_palette_overlap` or `matching_colored_part`. The evidence is each figure in colour, its black silhouette and one overview, with the colour row over the silhouette row. Read the overview to tell whether each figure is recognisable by silhouette alone. The check id is `lineup.pair`.

## The report

| Field | Meaning |
|---|---|
| `kind`, `schema_version` | `sprite-gen-sprite-acceptance`, `sprite-gen-action-colors` or `sprite-gen-lineup`; version 1 |
| `status`, `exit_code` | The worst check, and 0, 1 or 2 |
| `checks` | One record per check and action |
| `thresholds`, `ignored_threshold_keys` | The values in force, and the keys that were not used |
| `source` | What was read: paths, unit, action, and how the reference height was chosen |
| `evidence`, `evidence_tiles` | Evidence PNGs, relative to the report: per action, a contact sheet with each frame's number, height, gait phase, foot markers and the ground line |
| `suggested_fix_clauses` | By action, retake clauses for a video-sprite failure (`video-prompt --fix`, `video-set --fix`; [video-pipeline](video-pipeline.md#9-oklab-banded-colour-lock-attack-event-timeline--retake---fix-clauses)). Advice only: a clause never changes a verdict |

## Wiring a project

A project keeps its own data, and sprite-gen owns the method. That data is its engine metadata path and resource root, its anchor convention, calibrated thresholds, part labels and reference action. A wrapper writes one `--request` (or a `--config`) with those values, runs `$SPRITE_GEN_ROOT/.venv/bin/sprite-gen inspect-sprite`, and reads back the report and evidence. It never imports the method into its own environment. Checks that only make sense for one project, such as card art or character-lock reviews, stay in that project.

## Related

- [video-pipeline](video-pipeline.md): making the sequences these checks accept, including the motion paragraph every clip is filmed with
- [asset-tools](asset-tools.md#motion-and-contact-evidence): `inspect-motion`, the timing and contact measurement underneath
- [qa-motion](qa-motion.md): watching an image row as motion
