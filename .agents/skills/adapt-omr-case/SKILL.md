---
name: adapt-omr-case
description: >-
  End-to-end runbook for adapting a new OMR test case under `tests/cases/<N>`
  (`.json` or `.mb` template plus scanned answer sheets): diagnosing registration
  and bubble-reading failures, implementing zero-regression fixes, generating
  and visually auditing snapshots/previews, adding negative regression tests,
  and running iterative `pi` review loops. Use when asked to adapt, fix, or add
  expected snapshots for a new case directory in `tests/cases/`.
---

# Adapt OMR Test Case (`tests/cases/<N>`)

Follow this workflow when adapting a new answer-sheet test suite under `tests/cases/<N>`.

## 1. Inspect the Case & Run Baseline Dry-Run

1. Inspect the case files, template structure, and scan metadata:
   ```bash
   ls -la tests/cases/<N>
   find tests/cases/<N>/data -type f | sort
   file tests/cases/<N>/data/*/*
   ```
   Check for:
   - Template format: `.json` (`dwds`, `yms`, `xxds`, `sts`, `dtcqks`, `minrate`, `lx`) vs `.mb` XML.
   - Image dimensions per page (page 1 vs page 2 may have different DPIs/resolutions).
   - EXIF orientation tags (e.g. `orientation=lower-right` on reverse sides).
2. Visually inspect the scan images (and crop dense `KSH`/choice regions if needed) to establish ground truth for `PNO`, `QK`, `KSH`/barcode, and all objective questions.
3. Run the current CLI on every scan to record baseline behavior, then remove any temporary `*.annotated.png` files written next to the scans:
   ```bash
   for f in tests/cases/<N>/data/*/*; do
     page=$(( $(basename "$f" | sed 's/\..*//') - 1 ))
     echo "=== $f (page $page) ==="
     cargo run --quiet --release --bin omr -- scan tests/cases/<N>/<tpl> "$f" --page "$page" --json 2>&1 || true
   done
   rm -f tests/cases/<N>/data/*/*.annotated.png
   ```

## 2. Diagnose Root Causes Before Editing

- **Corner-mark registration failures**:
  - Measure actual printed mark bounding boxes vs declared `dwds` boxes and sampling window size (`0.8 * narrowest`), plus mean darkness inside the declared box and within ±80 px.
  - Check `minrate` and `registration::resolve_detect_options` (JSON `dwds` boxes are padded search windows around smaller rectangular marks, so square-window mean darkness can be 40–89 even on crisp scans).
  - Check scale/shift offset (e.g. 0.97× or anisotropic scale), `has_paper_border`, `on_ink`, and similarity-fit `misfit`.
- **Orientation / EXIF edge cases**:
  - If a reverse page has no OMR cells (`page.blocks` empty) and carries an EXIF orientation tag, confirm with the user whether to keep existing `Gray::open` / 0° behavior or add EXIF handling before changing global image-loading semantics.
- **Fill / reading issues**:
  - After confirming accurate registration, verify cell fill contrast and `needs_review` flags against the visual ground truth.

## 3. Implement Principled, Zero-Regression Fixes

- **Preserve explicit caller options**:
  - Never unconditionally override `options.min_mark_darkness` inside `registration::register` / `register_upright`.
  - Keep template-hint relaxation centralized in `registration::resolve_detect_options` (shared by `src/recognize.rs` and `src/rectify.rs`), relaxing only when `min_mark_darkness` equals `DEFAULT_MIN_MARK_DARKNESS` (`90.0`).
- **Protect against wrong-page / false registration**:
  - Ensure `register_upright` validates `layout_score > 2.0` on pages with answer cells when `mode == ContentAligned` or `|scale - 1.0| > 0.15` (do **not** unconditionally apply `layout_score > 2.0` to nominal-scale corner-registered scans without testing sparse/light templates such as `tests/cases/4`).
- **Add targeted regression tests** in `tests/recognition_snapshot.rs` when introducing or hardening registration rules:
  - Wrong-page negative test (e.g. back scan against front template rejected).
  - Blank white page rejected.
  - Explicit strict `min_mark_darkness` preserved across both `omr::register_scan` and `omr::rectify_scan`.

## 4. Generate Snapshots & Visually Audit

1. Regenerate snapshots and previews:
   ```bash
   cargo run --release --bin omr -- snapshot
   git status -s
   ```
2. Verify **zero unintended diffs** under `tests/cases/1..<N-1>/expected/`. Any diff in an existing case must be explicitly inspected and justified.
3. Audit every generated `tests/cases/<N>/expected/*/*.json` and `*.png`:
   - Confirm `page_number`, `candidate_number`/`barcode`, `absent`, `selections`, `multiple`, and `review_count` match visual ground truth 100%.
   - Visually check the annotated PNGs to confirm corner boxes and bubble boxes align accurately.

## 5. Run Full Verification

```bash
cargo test --release
cargo clippy --all-targets --all-features
```

Also spot-check batch & auto-page selection on the new case:
```bash
cargo build --release --bin omr
target/release/omr batch tests/cases/<N>/<tpl> tests/cases/<N>/data -p auto
```
Verify:
- All unit tests and `tests/recognition_snapshot.rs` pass (0 failures).
- `clippy` passes with 0 warnings under the workspace's strict `pedantic`/`nursery` deny lints.

## 6. Iterative `pi` Review Loop (When Requested)

When an independent review loop with `pi` is requested (up to 5 rounds):
1. Run read-only review:
   ```bash
   pi -p --no-session "对 tests/cases/<N> 适配改动进行只读复审与测试（不要修改文件），检查 git diff、快照准确性、负样本/边界条件，并运行 cargo test --release 和 cargo clippy --all-targets --all-features；列出所有问题或给出【无问题 / LGTM】。"
   ```
2. Address every valid P0/P1/P2 finding, re-run `cargo test --release` and `cargo clippy --all-targets --all-features` (and `snapshot` if outputs changed), then re-run `pi` until it returns an unconditional **LGTM** (or max 5 rounds).
