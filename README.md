# Problem 1.4: Intelligent Video Chunking

## Submission instructions

1. Install the **AIntropy Grader Bot** GitHub App (https://github.com/apps/aintropy-grader-bot) and grant it access to your fork, if you haven't already — we can't evaluate your submission without this.
2. Put your code under `src/`.
3. Put your write-up under `docs/` — markdown, slides, a notebook, or another format of your choosing are all fine, as long as it's committed in this repo.
4. Fill in `run.yaml` with the **exact** commands needed to set up and run your code. We run these commands exactly as written to evaluate your submission — this is the one part of the submission we read literally, not loosely: if `run.yaml` doesn't work, we can't see your code run.
5. Push to your own fork's default branch any time during your test's time limit. No pull request is needed or expected.

---

## Solution Overview: Content-Aware Intelligent Video Chunking

A multi-signal video segmenter that creates variable-duration, semantically coherent chunks tailored to specific video genres, replacing arbitrary fixed-length windows.

### Architecture Highlights
- **Multi-Signal Boundary Detection**: Linear-time forward scan evaluating visual scene transitions (color divergence, luminance cuts), speech pauses (audio energy dips), and motion dynamics.
- **Domain Policies**: Segment durations customized across 8+ domains (Meetings: 60-75s, Sports: 20s, Surveillance: 30s, General: 30s).
- **10% Sliding Overlap**: Preserves temporal and conversational continuity across boundaries.
- **Hierarchical Interval Schemas**: Emits parent (topic-level) and child (scene-level) interval manifests with deterministic UUIDs.

### Repository Layout
- `src/chunker.py`: Content-aware segmentation engine, boundary detectors, and policy registry.
- `docs/TASK4_INTELLIGENT_CHUNKING.md`: Boundary detection algorithms and domain policy benchmarks.
- `specs/`: Architectural schemas and interval definitions.
- `tests/`: Automated unit and integration test suite (9 passing tests).
- `run.yaml`: Evaluator entrypoint executed non-interactively by AIntropy Grader Bot.

### Commands & Execution
```bash
# 1. Setup
pip install -r requirements.txt

# 2. Run Solution / Benchmark
python src/main.py --help
python src/main.py benchmark-chunker

# 3. Run Automated Tests
pytest tests/ -v
```
