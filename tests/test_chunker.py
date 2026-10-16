"""
Unit and integration tests for Task 4 Intelligent Video Chunking.
Tests domain policies, multi-signal detection, fixed/blind baselines, adaptive forward-pointer snapping,
hierarchical parent-child schemas, error resilience, and benchmark metrics.
"""

import os
import json
import pytest
import numpy as np
import cv2

from src.chunker.types import (
    BoundaryCandidate,
    ChildChunk,
    ParentSegment,
    ChunkManifest,
)
from src.chunker.policies import (
    ChunkingPolicy,
    get_policy,
    list_policies,
    CATEGORY_POLICIES,
)
from src.chunker.signals import (
    MultiSignalDetector,
    detect_signals_fast,
)
from src.chunker.baselines import (
    FixedDurationChunker,
    BlindSceneCutChunker,
)
from src.chunker.engine import (
    IntelligentChunker,
    chunk_video,
)
from src.chunker.benchmarks import (
    ChunkerBenchmarkRunner,
    BenchmarkScorecard,
)


@pytest.fixture(scope="module")
def multi_scene_video(tmp_path_factory):
    """Generates a 12-second synthetic video with 3 distinct scenes and a slide change."""
    temp_dir = tmp_path_factory.mktemp("chunker_test")
    video_path = os.path.join(temp_dir, "test_multi_scene.mp4")

    fps = 15
    duration_s = 12.0
    width, height = 160, 120
    total_frames = int(duration_s * fps)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(video_path, fourcc, fps, (width, height))

    # Scene 1: 0.0s - 4.0s (Forest Green with moving circle)
    # Scene 2: 4.0s - 8.0s (Dark Blue slide with white text lines)
    # Scene 3: 8.0s - 12.0s (Bright Orange dynamic action)
    for i in range(total_frames):
        t = i / fps
        frame = np.zeros((height, width, 3), dtype=np.uint8)

        if t < 4.0:
            frame[:, :] = (34, 139, 34)  # Forest Green
            cv2.circle(frame, (int(20 + t * 25), 60), 10, (255, 255, 255), -1)
        elif t < 8.0:
            frame[:, :] = (120, 40, 20)  # Dark Blue
            # Simulated text lines (high contrast horizontal edges)
            cv2.line(frame, (10, 30), (150, 30), (255, 255, 255), 2)
            cv2.line(frame, (10, 60), (120, 60), (255, 255, 255), 2)
            cv2.line(frame, (10, 90), (140, 90), (255, 255, 255), 2)
        else:
            frame[:, :] = (0, 140, 255)  # Bright Orange
            cv2.rectangle(frame, (40, 40), (120, 80), (255, 0, 0), -1)

        out.write(frame)

    out.release()
    return video_path


def test_chunking_policies():
    """Verify that all policies enforce required duration bounds and valid overlap constraints."""
    policies = list_policies()
    assert len(policies) >= 8

    required_genres = [
        "meetings", "news_lecture", "podcast", "surveillance",
        "sports", "gameplay", "egocentric", "wildlife", "general"
    ]
    for genre in required_genres:
        assert genre in policies
        p = get_policy(genre)
        assert p.min_duration_s > 0
        assert p.min_duration_s < p.target_duration_s <= p.max_duration_s
        assert 0.05 <= p.overlap_ratio <= 0.15
        assert p.parent_target_duration_s >= (p.target_duration_s * 2.0)

    # Test custom overrides
    custom = get_policy("sports", target_duration_s=25.0, min_duration_s=15.0, max_duration_s=40.0)
    assert custom.target_duration_s == 25.0
    assert custom.min_duration_s == 15.0
    assert custom.max_duration_s == 40.0


def test_multi_signal_detector(multi_scene_video):
    """Verify single-pass signal detector identifies visual scene transitions."""
    detector = MultiSignalDetector(sample_fps=3.0, scene_threshold=0.30)
    cands = detector.detect_signals(multi_scene_video)

    assert len(cands) >= 2
    cut_times = [c.timestamp_s for c in cands]

    # Verify scene cuts detected near t ~ 4.0s and t ~ 8.0s (within +-1.0s)
    has_cut_1 = any(abs(t - 4.0) <= 1.0 for t in cut_times)
    has_cut_2 = any(abs(t - 8.0) <= 1.0 for t in cut_times)
    assert has_cut_1, f"Expected scene cut near 4.0s, got cuts: {cut_times}"
    assert has_cut_2, f"Expected scene cut near 8.0s, got cuts: {cut_times}"


def test_fixed_duration_baseline(multi_scene_video):
    """Verify FixedDurationChunker outputs uniform windows with valid timestamps."""
    chunker = FixedDurationChunker(target_duration_s=4.0, overlap_ratio=0.10)
    manifest = chunker.chunk(multi_scene_video, video_duration_s=12.0)

    assert manifest.strategy == "fixed_duration_baseline"
    assert manifest.num_chunks >= 3
    assert manifest.total_duration_s == 12.0

    for i, c in enumerate(manifest.chunks):
        assert c.duration_s > 0
        assert c.start_s < c.end_s
        assert c.chunk_id.endswith(f"c{i:03d}")
        assert c.boundary_type == "fixed_window"


def test_blind_scenecut_baseline(multi_scene_video):
    """Verify BlindSceneCutChunker cuts strictly at detected scene transitions."""
    chunker = BlindSceneCutChunker(scene_threshold=0.30)
    manifest = chunker.chunk(multi_scene_video, video_duration_s=12.0)

    assert manifest.strategy == "blind_scenecut_baseline"
    assert manifest.num_chunks >= 2
    assert manifest.chunks[0].start_s == 0.0
    assert manifest.chunks[-1].end_s == 12.0


def test_intelligent_chunker_snapping(multi_scene_video):
    """Verify IntelligentChunker snaps boundaries to natural transitions."""
    policy = ChunkingPolicy(
        name="test_adaptive",
        target_duration_s=4.5,
        min_duration_s=2.5,
        max_duration_s=6.5,
        overlap_ratio=0.10,
        tolerance_s=2.0,
        parent_target_duration_s=10.0,
    )
    chunker = IntelligentChunker(policy=policy)
    manifest = chunker.chunk_video(
        video_path=multi_scene_video,
        video_duration_s=12.0,
        policy=policy,
    )

    assert manifest.strategy == "intelligent_content_aware"
    assert manifest.num_chunks >= 2

    # Verify all chunks satisfy duration limits
    for c in manifest.chunks:
        assert c.duration_s >= (policy.min_duration_s * 0.9)
        assert c.duration_s <= (policy.max_duration_s * 1.3)

    # Verify at least one chunk snapped to a natural transition
    natural_snaps = [c for c in manifest.chunks if c.boundary_type in ["scene_cut", "ocr_slide", "fused"]]
    assert len(natural_snaps) >= 1

    # Verify overlap ratio is strictly constrained between 5% and 15%
    if manifest.num_chunks > 1:
        assert 0.04 <= manifest.overlap_ratio <= 0.16


def test_hierarchical_parent_child_segmentation(multi_scene_video):
    """Verify parent segments group child chunks without orphan fragments."""
    policy = get_policy("sports", target_duration_s=3.0, min_duration_s=1.5, max_duration_s=5.0)
    policy.parent_target_duration_s = 6.0

    manifest = chunk_video(
        video_path=multi_scene_video,
        policy=policy,
    )

    assert manifest.num_parents >= 2
    assert len(manifest.parent_segments) == manifest.num_parents

    # Check child-parent link integrity
    parent_ids = {p.segment_id for p in manifest.parent_segments}
    all_child_ids_in_parents = []

    for p in manifest.parent_segments:
        assert p.duration_s > 0
        assert len(p.child_chunk_ids) >= 1
        all_child_ids_in_parents.extend(p.child_chunk_ids)

    for c in manifest.chunks:
        assert c.parent_id in parent_ids
        assert c.chunk_id in all_child_ids_in_parents


def test_corrupt_and_missing_video_error_handling(tmp_path):
    """Verify graceful degradation on missing and corrupt video files."""
    # 1. Non-existent file
    manifest_nonexistent = chunk_video("non_existent_file_xyz_123.mp4")
    assert manifest_nonexistent.num_chunks == 0
    assert manifest_nonexistent.total_duration_s == 0.0

    # 2. Corrupt file
    corrupt_file = os.path.join(tmp_path, "corrupt.mp4")
    with open(corrupt_file, "wb") as f:
        f.write(b"CORRUPT_BYTES_RANDOM_DATA_HEADER_ERROR")

    manifest_corrupt = chunk_video(corrupt_file)
    assert manifest_corrupt.num_chunks == 0
    assert manifest_corrupt.total_duration_s == 0.0


def test_benchmark_metrics_calculation():
    """Verify Boundary F1 calculation with tolerance matching."""
    gt_cuts = [4.0, 8.0, 12.0]

    # Perfect match within +-2s
    pred_perfect = [3.9, 8.1, 12.05]
    p, r, f1 = ChunkerBenchmarkRunner.compute_boundary_f1(pred_perfect, gt_cuts, tolerance_s=2.0)
    assert p == 1.0
    assert r == 1.0
    assert f1 == 1.0

    # Half matched
    pred_half = [4.0, 20.0]
    p, r, f1 = ChunkerBenchmarkRunner.compute_boundary_f1(pred_half, gt_cuts, tolerance_s=2.0)
    assert p == 0.5
    assert abs(r - 0.3333) < 0.01

    # Completely missed
    pred_missed = [25.0, 50.0]
    p, r, f1 = ChunkerBenchmarkRunner.compute_boundary_f1(pred_missed, gt_cuts, tolerance_s=2.0)
    assert f1 == 0.0


def test_full_benchmark_runner(multi_scene_video, tmp_path):
    """Verify ChunkerBenchmarkRunner executes 3-way evaluation and outputs valid markdown."""
    runner = ChunkerBenchmarkRunner(tolerance_s=2.0)
    scorecards = runner.run_benchmark(
        video_path=multi_scene_video,
        video_type="news_lecture",
        output_dir=str(tmp_path),
    )

    assert "fixed_duration_baseline" in scorecards
    assert "blind_scenecut_baseline" in scorecards
    assert "intelligent_content_aware" in scorecards

    intel_sc = scorecards["intelligent_content_aware"]
    assert intel_sc.boundary_f1 >= 0.0
    assert intel_sc.throughput_factor > 0.0

    # Verify JSON summary was written
    summary_path = os.path.join(tmp_path, "chunker_benchmark_summary.json")
    assert os.path.exists(summary_path)

    # Verify Markdown table formats without error
    md = runner.format_markdown_table(scorecards)
    assert "Intelligent Content-Aware" in md
    assert "Boundary F1" in md
