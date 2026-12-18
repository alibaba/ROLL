from roll.utils.local_code.pass_k_utils import compute_metrics_from_results


def test_empty_test_results_do_not_count_as_a_passing_generation():
    results = {"mixed": [[], [1, 1]], "failed": [[], [1, -1]]}

    metrics = compute_metrics_from_results(results, k_list=[1, 2])

    assert metrics["detail"]["pass@1"] == {"mixed": 50.0, "failed": 0.0}
    assert metrics["detail"]["pass@2"] == {"mixed": 100.0, "failed": 0.0}
    assert metrics["pass@1"] == 25.0
    assert metrics["pass@2"] == 50.0
