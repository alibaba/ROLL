import asyncio
from collections import defaultdict
from typing import Dict, Optional, List, Any

import ray
from tqdm import tqdm
import torch

from roll.distributed.executor.cluster import Cluster
from roll.distributed.scheduler.protocol import DataProto
from roll.utils.logging import get_logger

logger = get_logger()


class RewardScheduler:
    """
    reward 服务化和generate不同, request接口：
        reward scheduler需要解决的是不同域的sample的reward计算问题, 不需要实现request粒度的接口；
        并且reward计算和vllm不同，vllm可以continue batch，所以可以动态add request, reward不行，
            直接rpc调用reward_cluster.compute_rewards即可(使用rpc方式调用，可以增加reward的数量，增大并发处理能力)

    reward scheduler需要解决的问题:
        按domain路由reward
        dp dispatch 均分/不足dp_size 的限制
    """

    def __init__(self):
        self.reward_clusters: Optional[Dict[str, Cluster]] = None
        self.pipeline_config = None
        self.progress_bar: Optional[tqdm] = None

    async def _toggle_states(self, reward_clusters: Dict[str, Any], method_name: str) -> None:
        refs: List[ray.ObjectRef] = []
        for reward_cluster in reward_clusters.values():
            refs.extend(getattr(reward_cluster, method_name)(blocking=False))
        if refs:
            await asyncio.gather(*refs)

    async def load_states(self, reward_clusters: Dict[str, Any]) -> None:
        await self._toggle_states(reward_clusters=reward_clusters, method_name="load_states")

    async def offload_states(self, reward_clusters: Dict[str, Any]) -> None:
        await self._toggle_states(reward_clusters=reward_clusters, method_name="offload_states")

    async def compute_rewards(self, data: DataProto, reward_clusters: Dict[str, Any], pipeline_config) -> DataProto:
        """
        保序返回rewards
        """
        self.pipeline_config = pipeline_config
        self.reward_clusters = reward_clusters
        data.batch["prompt_id"] = torch.arange(data.batch.batch_size[0], device=data.batch.device)

        # 按domain group by data
        grouped_data: Dict[str, DataProto] = data.group_by("domain")

        domain_rewards_refs: Dict[str, List[ray.ObjectRef]] = defaultdict(list)
        rewards_list: List[DataProto] = []
        completed_domains: List[str] = []
        current_domain: Optional[str] = None
        try:
            for domain, reward_cluster in reward_clusters.items():
                if domain not in grouped_data.keys():
                    continue
                current_domain = domain
                domain_rewards_refs[domain].extend(
                    reward_cluster.compute_rewards(data=grouped_data[domain], blocking=False)
                )

            for domain, domain_rewards_ref in list(domain_rewards_refs.items()):
                # 各reward的输出schema要求一致
                # reward worker compute_rewards 接口返回结果保序
                if domain not in grouped_data.keys():
                    continue
                current_domain = domain
                data = await asyncio.gather(*[ref.obj_ref for ref in domain_rewards_ref])
                domain_rewards: DataProto = DataProto.concat(data)
                domain_rewards.batch["prompt_id"] = grouped_data[domain].batch["prompt_id"]
                rewards_list.append(domain_rewards)
                completed_domains.append(domain)
                del domain_rewards_refs[domain]
        except BaseException as exc:
            # Cancel and drain every ref that was dispatched but not collected,
            # so a failed domain does not leave sibling reward tasks running
            # in the background. Completed domains are named in the log; the
            # partial rewards cannot be returned because the caller unions
            # them with the full batch and expects matching batch sizes.
            remaining_refs = [ref.obj_ref for refs in domain_rewards_refs.values() for ref in refs]
            _, pending_refs = (
                ray.wait(remaining_refs, num_returns=len(remaining_refs), timeout=0) if remaining_refs else ([], [])
            )
            for obj_ref in pending_refs:
                try:
                    ray.cancel(obj_ref, force=False)
                except Exception as cancel_exc:
                    logger.warning(f"Failed to cancel reward task for domain={current_domain}: {cancel_exc}")
            if remaining_refs:
                await asyncio.gather(*remaining_refs, return_exceptions=True)
            logger.error(
                f"Reward computation failed for domain={current_domain}, "
                f"completed domains={completed_domains}, "
                f"cancelled {len(pending_refs)} remaining reward task(s): {exc}"
            )
            raise

        rewards = DataProto.concat(rewards_list)

        # reorder
        _, sorted_indices = torch.sort(rewards.batch["prompt_id"])
        rewards.reorder(indices=sorted_indices)
        rewards.pop("prompt_id")

        return rewards
