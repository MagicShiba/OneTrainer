from collections import Counter

from mgds.PipelineModule import PipelineModule, SkipSampleError
from mgds.pipelineModuleTypes.SerialPipelineModule import SerialPipelineModule
from mgds.pipelineModules.AspectBatchSorting import AspectBatchSorting as MgdsAspectBatchSorting

import torch


class AspectBatchSorting(MgdsAspectBatchSorting):
    """Batch by resolution while padding each non-empty bucket instead of dropping its remainder."""

    def _AspectBatchSorting__shuffle(self):
        rand = self._get_rand(self.current_variation)
        bucket_dict = {key: value.copy() for key, value in self.bucket_dict.items()}
        batches = []

        for bucket_key, samples in bucket_dict.items():
            if not samples:
                continue
            rand.shuffle(samples)
            remainder = len(samples) % self.batch_size
            if remainder:
                samples.extend(samples[:self.batch_size - remainder])
            batches.extend((bucket_key, i) for i in range(len(samples) // self.batch_size))

        rand.shuffle(batches)
        index_list = []
        for bucket_key, bucket_index in batches:
            bucket = bucket_dict[bucket_key]
            index_list.extend(bucket[bucket_index * self.batch_size:(bucket_index + 1) * self.batch_size])
        return index_list


class InlineAspectBatchSorting(PipelineModule, SerialPipelineModule):
    """Stream resolution batches, padding each final bucket and keeping buffered tensors on the host."""

    def __init__(self, resolution_in_name: str, names: list[str], batch_size: int):
        super().__init__()
        self.resolution_in_name = resolution_in_name
        self.names = names
        self.batch_size = batch_size
        self.bucket_dict = {}
        self.in_index_list = []
        self.next_in_cache_index = 0
        self.current_resolution = None
        self.has_items = False

    def approximate_length(self) -> int:
        # Count padded buckets so the outer MGDS loader reports the actual number of batches. Corrupt samples may
        # still reduce this estimate because they are discovered only when the serial pipeline loads them.
        counts = Counter()
        for index in range(self._get_previous_length(self.resolution_in_name)):
            try:
                resolution = self._get_previous_item(self.current_variation, self.resolution_in_name, index)
            except SkipSampleError:
                continue
            counts[resolution] += 1
        return sum((count + self.batch_size - 1) // self.batch_size * self.batch_size for count in counts.values())

    def has_next(self) -> bool:
        return self.has_items

    def get_inputs(self) -> list[str]:
        return [self.resolution_in_name] + self.names

    def get_outputs(self) -> list[str]:
        return self.names

    def _load_item(self, index: int) -> dict:
        item = {}
        for name in self.names:
            value = self._get_previous_item(self.current_variation, name, index)
            if torch.is_tensor(value) and value.device.type != "cpu":
                value = value.to(device="cpu")
            item[name] = value
        return item

    def _fill_cache(self):
        if self.current_resolution is not None:
            return

        while self.next_in_cache_index < len(self.in_index_list):
            in_index = self.in_index_list[self.next_in_cache_index]
            self.next_in_cache_index += 1
            try:
                item = self._load_item(in_index)
                resolution = item.get(self.resolution_in_name)
                if resolution is None:
                    resolution = self._get_previous_item(self.current_variation, self.resolution_in_name, in_index)
            except SkipSampleError:
                continue

            bucket = self.bucket_dict.setdefault(resolution, [])
            bucket.append(item)
            if len(bucket) == self.batch_size:
                self.current_resolution = resolution
                self.has_items = True
                return

        # Pad every remaining bucket independently. This preserves aspect compatibility and avoids dropping tails.
        for resolution, bucket in self.bucket_dict.items():
            if bucket:
                remainder = len(bucket) % self.batch_size
                if remainder:
                    bucket.extend(bucket[:self.batch_size - remainder])
                self.current_resolution = resolution
                self.has_items = True
                return

        self.has_items = False

    def start(self, variation: int, start_index: int):
        self.bucket_dict = {}
        self.in_index_list = list(range(self._get_previous_length(self.resolution_in_name)))
        self._get_rand(variation).shuffle(self.in_index_list)
        self.next_in_cache_index = start_index
        self.current_resolution = None
        self.has_items = False
        self._fill_cache()

    def get_next_item(self) -> dict:
        bucket = self.bucket_dict[self.current_resolution]
        item = bucket.pop(0)
        if not bucket:
            self.current_resolution = None
            self._fill_cache()
        return item
