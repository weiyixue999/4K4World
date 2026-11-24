"""Fixed posed inference scenes use the same RGB pyramid and depth as training."""

from .frustum_depth2voxel_dataset_test import FrustumDepth2Voxel4KTestDataset


class Frustum4KInferenceDataset(FrustumDepth2Voxel4KTestDataset):
    """Read context only; held-out targets and evaluation masks are never inputs."""

    def __getitem__(self, index):
        record = self.evaluation_records[index]
        selection = record.prepared_selection()
        selection["target_frames"] = None
        return self.read_instance(
            {"type": record.dataset_type, "path": record.manifest_path.parent},
            prepared_selection=selection,
            load_targets=False,
        )
