import ray

from roll.configs.base_config import PPOConfig
from roll.distributed.executor.cluster import Cluster
from roll.distributed.scheduler.protocol import DataProto
from roll.utils.functionals import reduce_metrics_list
import logging

logger = logging.getLogger(__name__)


def _max_numeric_metrics(results) -> dict:
    merged = {}
    for result in results or []:
        if not isinstance(result, dict):
            continue
        for key, value in result.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            merged[key] = max(float(merged.get(key, 0.0)), float(value))
    return merged


class ModelUpdateGroup:
    def __init__(self, src_cluster: Cluster, tgt_cluster: Cluster, pipeline_config: PPOConfig, frequency=1):
        self.src_cluster = src_cluster
        self.tgt_cluster = tgt_cluster
        self.frequency = frequency
        self.pipeline_config = pipeline_config
        self.model_update_name = f"model_update/{self.src_cluster.cluster_name}_2_{self.tgt_cluster.cluster_name}"
        self._has_updated = False
        train_devices = set(src_cluster.worker_config.device_mapping or [])
        infer_devices = set(tgt_cluster.worker_config.device_mapping or [])

        self.post_load_in_reader = bool(
            getattr(src_cluster.worker_config, "enable_mooncake_reshard", False)
        )

        assert (max(train_devices) - min(train_devices)) == (len(train_devices) - 1), f"{train_devices=} must be continuous"
        assert (max(infer_devices) - min(infer_devices)) == (len(infer_devices) - 1), f"{infer_devices=} must be continuous"

        setup_results = ray.get(
            [
                train_worker.setup_model_update.remote(
                    infer_cluster=self.tgt_cluster, model_update_name=self.model_update_name
                )
                for train_worker in self.src_cluster.workers
            ]
        )
        self.init_metrics = _max_numeric_metrics(setup_results)
        if self.init_metrics:
            logger.info(
                "[init] weight transport %s",
                " ".join(f"{key}={value:.3f}" for key, value in sorted(self.init_metrics.items())),
            )

    def model_update(self, step=None):
        if self._has_updated and step % self.frequency != 0:
            return {}

        dataprotos: list[DataProto] = ray.get(
            [
                train_worker.start_model_update.remote(model_update_name=self.model_update_name)
                for train_worker in self.src_cluster.workers
            ]
        )
        self._has_updated = True
        return reduce_metrics_list([dataproto.meta_info["metrics"] for dataproto in dataprotos])
