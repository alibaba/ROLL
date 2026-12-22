from roll.pipeline.rlvr.rewards.detection_reward_worker import greedy_match_by_iou_max_iou_first


def test_best_pair_is_removed_even_when_it_is_not_last():
    left = {"label": "cat", "bbox_2d": [0, 0, 10, 10]}
    right = {"label": "dog", "bbox_2d": [20, 0, 30, 10]}
    partial = {"label": "dog", "bbox_2d": [20, 0, 28, 10]}
    matches = greedy_match_by_iou_max_iou_first([left, partial], [right, left], 0.5)
    assert matches == [
        {"pred_idx": 0, "gt_idx": 1, "iou": 1.0},
        {"pred_idx": 1, "gt_idx": 0, "iou": 0.8},
    ]


def test_below_threshold_pair_does_not_reuse_best_overlap():
    left = {"label": "cat", "bbox_2d": [0, 0, 10, 10]}
    right = {"label": "cat", "bbox_2d": [20, 0, 30, 10]}
    matches = greedy_match_by_iou_max_iou_first([left, right], [left], 0.5)
    assert matches == [{"pred_idx": 0, "gt_idx": 0, "iou": 1.0}]
