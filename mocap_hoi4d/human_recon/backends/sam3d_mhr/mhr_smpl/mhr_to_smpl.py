# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""PyTorch-based fitting classes for MHR and SMPL model conversion

This module provides PyTorch-based optimization tools for fitting MHR and SMPL models
to target vertex positions. It implements staged optimization approaches using PyTorch's
Adam optimizer and GPU acceleration.
"""

import logging
import os
import dataclasses
from abc import ABC, abstractmethod
from functools import lru_cache, cached_property
from typing import Any, NamedTuple, Callable

import numpy as np
import smplx
import torch
import torch.optim
import trimesh
from tqdm import tqdm

logger = logging.getLogger(__name__)

_DIR = os.path.dirname(os.path.abspath(__file__))

# Part mask files
HEAD_HAND_MASK_FILE = os.path.join(_DIR, "assets/head_hand_mask.npz")
MHR_FACE_MASK_FILE =  os.path.join(_DIR, "assets/mhr_face_mask.ply")

# Subsampled mhr vertices
SUBSAMPLED_VERTEX_INDICES_FILE = os.path.join(_DIR, "./assets/subsampled_vertex_indices.npy")

# Model template mesh mapping files
SMPL2MHR_MAPPING_FILE  = os.path.join(_DIR, "./assets/smpl2mhr_mapping.npz")
SMPLX2MHR_MAPPING_FILE = os.path.join(_DIR, "./assets/smplx2mhr_mapping.npz")
MHR2SMPL_MAPPING_FILE  = os.path.join(_DIR, "./assets/mhr2smpl_mapping.npz")
MHR2SMPLX_MAPPING_FILE = os.path.join(_DIR, "./assets/mhr2smplx_mapping.npz")

# MHR faces.
MHR_FACES_FILE = os.path.join(_DIR, "assets/mhr_faces.npy")

_NUM_VERTICES_SMPL = 6890
_NUM_VERTICES_SMPLX = 10475


@dataclasses.dataclass
class ConversionResult:
    """Data structure containing the results of SMPL to MHR conversion."""

    result_meshes: list[trimesh.Trimesh] | None = None
    result_vertices: np.ndarray | None = None
    result_parameters: dict[str, torch.Tensor] | None = None
    result_errors: np.ndarray | None = None


class ChunkedSequence:
    """Manages chunked processing of a frame sequence with overlapping boundaries."""

    def __init__(
        self, num_frames: int, num_chunks: int, num_overlapping_frames: int = 0
    ) -> None:
        """Initialize a chunked sequence."""
        self.num_frames = num_frames
        self.num_chunks = num_chunks
        self.num_overlapping_frames = num_overlapping_frames
        self._chunk_boundaries = self._calculate_chunk_boundaries()

    def _calculate_chunk_boundaries(self) -> list[tuple[int, int]]:
        """Calculate start and end indices for each chunk with overlaps."""
        if self.num_chunks <= 0:
            return []

        if self.num_chunks == 1:
            return [(0, self.num_frames)]

        total_overlap = (self.num_chunks - 1) * self.num_overlapping_frames
        base_chunk_size = (self.num_frames + total_overlap) // self.num_chunks
        extra_frames = (self.num_frames + total_overlap) % self.num_chunks

        boundaries = []
        current_pos = 0

        for i in range(self.num_chunks):
            chunk_size = base_chunk_size + (1 if i < extra_frames else 0)

            start_idx = current_pos
            end_idx = start_idx + chunk_size

            start_idx = max(0, min(start_idx, self.num_frames))
            end_idx = max(start_idx, min(end_idx, self.num_frames))

            boundaries.append((start_idx, end_idx))
            current_pos = end_idx - self.num_overlapping_frames

        if boundaries and boundaries[-1][1] != self.num_frames:
            last_start = boundaries[-1][0]
            boundaries[-1] = (last_start, self.num_frames)

        return boundaries

    def get_frame_indices(
        self, current_iteration: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Get current and previous frame indices for one frame from each chunk."""
        current_indices = []
        previous_indices = []

        for start_idx, end_idx in self._chunk_boundaries:
            current_frame_idx = start_idx + current_iteration

            if current_frame_idx >= end_idx or current_frame_idx >= self.num_frames:
                continue

            current_indices.append(current_frame_idx)

            if current_iteration > 0:
                prev_idx = start_idx + current_iteration - 1
                if prev_idx >= start_idx and prev_idx < end_idx:
                    previous_indices.append(prev_idx)
                else:
                    previous_indices.append(prev_idx)

        return np.array(current_indices, dtype=np.int64), np.array(
            previous_indices, dtype=np.int64
        )

    def get_chunk_boundaries(self) -> list[tuple[int, int]]:
        """Get the start and end indices for all chunks."""
        return self._chunk_boundaries.copy()

    def get_chunk_size(self, chunk_idx: int) -> int:
        """Get the number of frames in a specific chunk."""
        if chunk_idx < 0 or chunk_idx >= len(self._chunk_boundaries):
            return 0
        start_idx, end_idx = self._chunk_boundaries[chunk_idx]
        return end_idx - start_idx

    def get_num_iterations(self) -> int:
        """Get the minimum number of iterations needed to iterate over all frame indices."""
        if not self._chunk_boundaries:
            return 0

        max_chunk_size = max(
            end_idx - start_idx for start_idx, end_idx in self._chunk_boundaries
        )
        return max_chunk_size


class ConversionConstants:
    """Constants used for SMPL-MHR conversion process.

    This class centralizes all magic numbers and thresholds used throughout
    the conversion pipeline to improve maintainability and documentation.
    """

    # Error thresholds
    # Default threshold (in cm) for detecting failure cases in SMPL->MHR conversion.
    # Values above 0.8cm indicate poor vertex alignment between SMPL and MHR meshes
    # and trigger reprocessing with interpolation-based refinement.
    DEFAULT_ERROR_THRESHOLD = 0.8

    # Interpolation parameters
    # Number of intermediate steps when interpolating SMPL parameters from zero
    # to target values during failure case reprocessing. More steps provide
    # smoother transitions but increase computation time.
    DEFAULT_INTERPOLATION_STEPS = 4

    # Frame selection parameters
    # Multiplier for determining when to subsample frames during identity estimation.
    # If num_frames > (SUBSAMPLING_MULTIPLIER * num_selected_frames), then subsample
    # every nth frame where n = num_frames / SUBSAMPLING_MULTIPLIER.
    # This prevents excessive computation on very long sequences.
    SUBSAMPLING_MULTIPLIER = 256

    # Batch processing parameters
    # Default batch size for processing frames in chunks to manage GPU memory.
    # Larger batches are faster but require more memory.
    DEFAULT_BATCH_SIZE = 256

    # Coordinate system conversion factors
    # MHR uses centimeters while SMPL uses meters, requiring conversion.
    METERS_TO_CENTIMETERS = 100.0
    CENTIMETERS_TO_METERS = 0.01


# Constants for optimization
class OptimizationConstants:
    """Constants used throughout the optimization process."""

    # Frame selection and subsampling
    SUBSAMPLING_THRESHOLD_MULTIPLIER = 256
    DEFAULT_IDENTITY_FRAMES = 16
    TRACKING_THRESHOLD_MULTIPLIER = 16

    # Weight thresholds for head optimization
    HEAD_WEIGHT_THRESHOLD = 1.0
    HEAD_VERTEX_THRESHOLD = 0.0

    # Expression regularization
    EXPRESSION_REGULARIZATION_WEIGHT = 1e4
    EXPRESSION_REGULARIZATION_THRESHOLD = 0.3

    # Vertex loss weights
    HEAD_VERTEX_LOSS_WEIGHT = 100.0
    INITIAL_EDGE_WEIGHT = 1.0
    REDUCED_EDGE_WEIGHT = 0.1

    # Learning rate milestones
    SCHEDULER_MILESTONE_1 = 100
    SCHEDULER_MILESTONE_2 = 200
    SCHEDULER_GAMMA = 0.1

    # Optimization stage thresholds
    EDGE_TO_VERTEX_TRANSITION_EPOCH = 50

    # Tracking optimization parameters
    TRACKING_HEAD_FIT_ITERATIONS_STAGE_1 = 20
    TRACKING_HEAD_FIT_ITERATIONS_STAGE_2 = 40
    TRACKING_HEAD_FIT_ITERATIONS_DISABLED = 0
    TRACKING_POSE_STAGE_1_ITERATION = 4
    TRACKING_POSE_STAGE_2_ITERATION = 10
    TRACKING_POSE_STAGE_3_ITERATION = 10
    TRACKING_ALL_PARAMS_ITERATION = 80

    # Tracking learning rates
    TRACKING_HEAD_LR_STAGE_1 = 0.1
    TRACKING_HEAD_LR_STAGE_2 = 0.02
    TRACKING_POSE_LR = 0.01
    TRACKING_ALL_PARAMS_LR = 0.002

    # SMPL optimization constants
    SMPL_TRACKING_COARSE_ITERATION_1 = 4
    SMPL_TRACKING_COARSE_ITERATION_2 = 20
    SMPL_TRACKING_COARSE_ITERATION_3 = 10
    SMPL_TRACKING_FINE_ITERATIONS = 100
    SMPL_TRACKING_LR_COARSE = 0.05
    SMPL_TRACKING_LR_FINE = 0.005
    SMPL_EDGE_TO_VERTEX_TRANSITION_EPOCH = 50


class OptimizationStage(NamedTuple):
    """Configuration for a single optimization stage."""

    parameters: list[str]
    iterations: int
    learning_rate: float
    gradient_masks: dict[str, torch.Tensor]


class BasePyTorchFitting(ABC):
    """Base class for PyTorch-based model fitting.

    Provides common utilities and interface for MHR and SMPL model fitting using PyTorch.
    Subclasses must implement the fit() method for model-specific optimization logic.
    """

    def __init__(self, device: str = "cuda", batch_size: int = 256) -> None:
        """Initialize the base PyTorch fitting instance.

        Args:
            device: Device to use for computation (default: "cuda")
            batch_size: Batch size for processing frames
        """
        self._device = device
        self._batch_size = batch_size

    def _to_tensor(self, data: torch.Tensor | np.ndarray) -> torch.Tensor:
        """Convert input data to tensor on the appropriate device.

        Args:
            data: Input data as numpy array or torch tensor

        Returns:
            Tensor on the specified device
        """
        if isinstance(data, torch.Tensor):
            return data.float().to(self._device)
        return torch.from_numpy(data).float().to(self._device)

    def _select_frames_for_identity_estimation(
        self,
        target_vertices: torch.Tensor,
        template_vertices: torch.Tensor,
        faces: np.ndarray,
        num_selected_frames: int = OptimizationConstants.DEFAULT_IDENTITY_FRAMES,
    ) -> np.ndarray:
        """Select frames for identity estimation based on edge distance.

        This method selects frames that are most similar to the template mesh
        based on edge distance, which helps in estimating a stable identity/shape.

        Args:
            target_vertices: Target vertices tensor [B, V, 3]
            template_vertices: Template mesh vertices [V, 3]
            faces: Mesh face connectivity [F, 3]
            num_selected_frames: Number of frames to select

        Returns:
            Array of selected frame indices
        """
        import trimesh

        tmp_mesh = trimesh.Trimesh(
            template_vertices.cpu().numpy(), faces, process=False
        )
        edges = tmp_mesh.edges_unique.copy()

        original_num_frames = target_vertices.shape[0]
        num_selected_frames = min(original_num_frames, num_selected_frames)
        subsampling_threshold = (
            OptimizationConstants.SUBSAMPLING_THRESHOLD_MULTIPLIER * num_selected_frames
        )
        if original_num_frames > subsampling_threshold:
            process_every_n_frames = (
                original_num_frames
                // OptimizationConstants.SUBSAMPLING_THRESHOLD_MULTIPLIER
            )
            logger.info(
                f"There are too many ({original_num_frames}) frames."
                f"Subsampling every {process_every_n_frames} frame for identity estimation."
            )
            target_vertices = target_vertices[::process_every_n_frames]
            logger.info(
                f"This leads to {target_vertices.shape[0]} frames for identity estimation."
            )

        num_frames = target_vertices.shape[0]
        # Keep errors on GPU for efficiency
        errors = torch.full(
            [num_frames], float("inf"), device=self._device, dtype=torch.float32
        )

        source_edges = template_vertices[edges[:, 1]] - template_vertices[edges[:, 0]]

        for batch_start in range(0, num_frames, self._batch_size):
            batch_end = min(batch_start + self._batch_size, num_frames)

            target_verts_batch = target_vertices[batch_start:batch_end]
            target_edge_vecs = (
                target_verts_batch[:, edges[:, 1], :]
                - target_verts_batch[:, edges[:, 0], :]
            )

            dist = torch.norm(source_edges - target_edge_vecs, dim=-1).mean(dim=1)
            errors[batch_start:batch_end] = dist

        # Single CPU transfer at the end
        selected_frame_indices = (
            torch.argsort(errors)[:num_selected_frames].cpu().numpy()
        )

        return selected_frame_indices

    @abstractmethod
    def fit(
        self,
        target_vertices: torch.Tensor,
        single_identity: bool,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """Fit model to target vertices.

        This method must be implemented by subclasses to provide model-specific
        fitting logic.

        Args:
            target_vertices: Target vertices to fit to
            single_identity: Whether to use a single identity for all frames
            **kwargs: Additional model-specific parameters

        Returns:
            Dictionary containing fitted model parameters
        """
        pass


class PyTorchSMPLFitting(BasePyTorchFitting):
    """Class for fitting SMPL models using PyTorch optimization.

    This class provides PyTorch-based optimization for fitting SMPL(X) body models
    to target vertex positions using Adam optimizer.
    """

    def __init__(
        self,
        smpl_model: smplx.SMPLX,
        smpl_edges: torch.Tensor,
        smpl_model_type: str,
        hand_pose_dim: int,
        device: str = "cuda",
        batch_size: int = 256,
    ) -> None:
        """Initialize the PyTorch SMPL fitting instance.

        Args:
            smpl_model: The SMPL(X) body model to fit
            smpl_edges: Edge connectivity for the SMPL mesh
            smpl_model_type: Type of SMPL model ("smpl" or "smplx")
            hand_pose_dim: Dimension of hand pose parameters
            device: Device to use for computation (default: "cuda")
            batch_size: Batch size for processing frames
        """
        super().__init__(device=device, batch_size=batch_size)
        self._smpl_model = smpl_model
        self._smpl_edges = smpl_edges
        self._smpl_model_type = smpl_model_type
        self._hand_pose_dim = hand_pose_dim

    def fit(
        self,
        target_vertices: torch.Tensor,
        single_identity: bool,
        is_tracking: bool,
        known_parameters: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Fit SMPL model to target vertices using PyTorch optimizer.

        Args:
            target_vertices: Target vertices in SMPL mesh topology for each frame
            single_identity: Whether to use a single identity (betas) for all frames
            is_tracking: Whether to use tracking information to initialize fitting parameters
            known_parameters: Dictionary of known parameters to keep constant

        Returns:
            Dictionary containing fitted SMPL parameters
        """
        num_frames = target_vertices.shape[0]
        target_vertices_center = 0.5 * (
            target_vertices.min(1)[0] + target_vertices.max(1)[0]
        )
        target_vertices -= target_vertices_center[:, None, :]

        if known_parameters is None:
            known_parameters = {}

        if single_identity and is_tracking:
            logger.info("Select frames to estimate body shape...")
            selected_frame_indices = self._select_frames_for_identity_estimation(
                target_vertices
            )

            logger.info("Optimize the identity...")
            variables = self._optimize_smpl(
                target_vertices[selected_frame_indices],
                single_identity=False,
            )

            with torch.no_grad():
                errors = self._evaluate_conversion_error(variables, target_vertices)
                frame_weights = self._to_tensor(errors.max() / errors)
                frame_weights = frame_weights / frame_weights.sum()
                known_parameters["betas"] = (
                    frame_weights[..., None] * variables["betas"]
                ).sum(0, keepdim=True)

        if is_tracking and target_vertices.shape[0] > 16 * self._batch_size:
            logger.info("Optimize parameters for each frame by tracking...")
            variables = self._track_smpl(
                target_vertices, single_identity, known_parameters
            )
        else:
            logger.info("Optimize each frames...")
            variables = self._optimize_smpl(
                target_vertices,
                single_identity=single_identity,
                known_parameters=known_parameters,
            )

        logger.info("Optimization completed, returning results...")

        with torch.no_grad():
            variables["transl"] += target_vertices_center
        target_vertices += target_vertices_center[:, None, :]
        # Return parameters as dictionary
        if single_identity:
            variables["betas"] = variables["betas"][:1].expand(num_frames, -1)
        if self._smpl_model_type == "smplx":
            return variables
        else:
            return {
                "betas": variables["betas"],
                "body_pose": variables["body_pose"],
                "global_orient": variables["global_orient"],
                "transl": variables["transl"],
            }

    def _select_frames_for_identity_estimation(
        self, target_vertices: torch.Tensor, num_selected_frames: int = 16
    ) -> np.ndarray:
        """Select frames for identity estimation based on edge distance."""
        return super()._select_frames_for_identity_estimation(
            target_vertices=target_vertices,
            template_vertices=self._smpl_model.v_template,
            faces=self._smpl_model.faces,
            num_selected_frames=num_selected_frames,
        )

    def _evaluate_conversion_error(
        self,
        fitting_parameter_results: dict[str, torch.Tensor],
        target_vertices: torch.Tensor,
    ) -> np.ndarray:
        """
        Compute conversion errors in average vertex distance.

        Args:
            fitting_parameter_results: Dictionary containing SMPL fitting results
            target_vertices: Target vertices tensor in SMPL mesh topology [B, V, 3]

        Returns:
            Array of average vertex distance errors for each frame
        """
        num_frames = len(fitting_parameter_results["betas"])
        error_lists = []

        # Process frames in batches for better memory efficiency
        for batch_start in range(0, num_frames, self._batch_size):
            batch_end = min(batch_start + self._batch_size, num_frames)
            batch_indices = range(batch_start, batch_end)

            # Prepare batch parameters for SMPL model
            betas_batch = torch.stack(
                [fitting_parameter_results["betas"][i] for i in batch_indices],
                dim=0,
            )
            body_pose_batch = torch.stack(
                [fitting_parameter_results["body_pose"][i] for i in batch_indices],
                dim=0,
            )
            global_orient_batch = torch.stack(
                [fitting_parameter_results["global_orient"][i] for i in batch_indices],
                dim=0,
            )
            transl_batch = torch.stack(
                [fitting_parameter_results["transl"][i] for i in batch_indices],
                dim=0,
            )

            # Handle SMPLX-specific parameters if they exist
            if "left_hand_pose" in fitting_parameter_results:
                left_hand_pose_batch = torch.stack(
                    [
                        fitting_parameter_results["left_hand_pose"][i]
                        for i in batch_indices
                    ],
                    dim=0,
                )
                right_hand_pose_batch = torch.stack(
                    [
                        fitting_parameter_results["right_hand_pose"][i]
                        for i in batch_indices
                    ],
                    dim=0,
                )
            else:
                left_hand_pose_batch = torch.zeros(
                    len(batch_indices), 6, device=self._device
                )
                right_hand_pose_batch = torch.zeros(
                    len(batch_indices), 6, device=self._device
                )

            # Generate additional SMPLX parameters if needed
            current_batch_size = batch_end - batch_start
            jaw_pose_batch = torch.zeros(
                [current_batch_size, 1, 3], device=self._device
            )
            leye_pose_batch = torch.zeros(
                [current_batch_size, 1, 3], device=self._device
            )
            reye_pose_batch = torch.zeros(
                [current_batch_size, 1, 3], device=self._device
            )

            # Handle expression parameters for SMPLX
            if "expression" in fitting_parameter_results:
                expression_batch = torch.stack(
                    [fitting_parameter_results["expression"][i] for i in batch_indices],
                    dim=0,
                )
            else:
                expression_batch = torch.zeros(
                    current_batch_size,
                    self._smpl_model.num_expression_coeffs,
                    device=self._device,
                )

            # Generate vertices for the entire batch using SMPL model
            smpl_output = self._smpl_model(
                betas=betas_batch.to(self._device),
                body_pose=body_pose_batch.to(self._device),
                global_orient=global_orient_batch.to(self._device),
                transl=transl_batch.to(self._device),
                left_hand_pose=left_hand_pose_batch.to(self._device),
                right_hand_pose=right_hand_pose_batch.to(self._device),
                jaw_pose=jaw_pose_batch,
                leye_pose=leye_pose_batch,
                reye_pose=reye_pose_batch,
                expression=expression_batch.to(self._device),
            )
            batch_vertices = smpl_output.vertices

            batch_target_vertices = target_vertices[batch_start:batch_end]
            batch_errors = torch.sqrt(
                ((batch_vertices - batch_target_vertices) ** 2).sum(-1)
            ).mean(1)
            batch_errors = batch_errors.detach().cpu().numpy().tolist()

            error_lists.extend(batch_errors)

        return np.array(error_lists)

    def _track_smpl(
        self,
        target_vertices: torch.Tensor,
        single_identity: bool,
        known_parameters: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Track SMPL(X) model parameters for each frame.

        Args:
            target_vertices: Target vertices tensor in SMPL(X) mesh topology [B, V, 3]
            single_identity: If True, uses a single identity parameter for all frames
            known_parameters: Known parameters to be used as constant during optimization

        Returns:
            Dictionary containing tracked SMPL(X) model parameters
        """
        num_frames = target_vertices.shape[0]
        chunk_iterator = ChunkedSequence(
            num_frames, self._batch_size, num_overlapping_frames=1
        )
        max_chunk_size = chunk_iterator.get_num_iterations()

        parameters = self._define_trainable_variables(
            num_frames, single_identity=single_identity
        )
        if known_parameters is None:
            known_parameters = {}

        for k, v in parameters.items():
            parameters[k] = v.requires_grad_(False)
            if k in known_parameters:
                parameters[k] = known_parameters[k].requires_grad_(False)

        disable_inner = len(getattr(tqdm, "_instances", [])) > 0
        for i in tqdm(range(max_chunk_size), disable=disable_inner):
            batch_frame_indices, previous_frame_indices = (
                chunk_iterator.get_frame_indices(i)
            )

            batch_vertices = target_vertices[batch_frame_indices]

            # Estimate the first frame of each chunk.
            if i == 0:
                # Initialize parameters
                batch_parameters = self._optimize_smpl(
                    batch_vertices,
                    single_identity=single_identity,
                    known_parameters=known_parameters,
                )
            else:
                # Track the rest frames of each chunk.
                last_batch_parameters = {}
                for k, v in parameters.items():
                    if k not in known_parameters:
                        last_batch_parameters[k] = v[previous_frame_indices]
                batch_parameters = self._optimize_smpl(
                    batch_vertices,
                    single_identity=single_identity,
                    iterations=((4, 20, 10), 100),
                    learning_rates=(0.05, 0.005),
                    known_parameters=known_parameters,
                    parameter_initialization=last_batch_parameters,
                )

            for k, _ in parameters.items():
                if k not in known_parameters:
                    parameters[k][batch_frame_indices] = batch_parameters[k]

        return parameters

    def _optimize_smpl(
        self,
        target_vertices: torch.Tensor,
        single_identity: bool,
        iterations: tuple[tuple[int, int, int], int] = ((40, 80, 40), 300),
        learning_rates: tuple[float, float] = (0.1, 0.01),
        known_parameters: dict[str, torch.Tensor] | None = None,
        parameter_initialization: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Optimize SMPL(X) model parameters for each frame.

        Args:
            target_vertices: Target vertices tensor in SMPL(X) mesh topology [B, V, 3]
            single_identity: If True, uses a single identity parameter for all frames
            iterations: Number of iterations for each stage of optimization
            learning_rates: Learning rates for each stage
            known_parameters: Known parameters to be used as constant during optimization
            parameter_initialization: Initial parameter values

        Returns:
            Dictionary containing optimized SMPL(X) model parameters
        """
        disable_inner_message = len(getattr(tqdm, "_instances", [])) > 0
        num_frames = target_vertices.shape[0]

        # Define variables for optimization.
        variables = self._define_trainable_variables(
            num_frames,
            single_identity,
            known_variables=known_parameters,
            variable_initialization=parameter_initialization,
        )
        if not disable_inner_message:
            logger.info("Initial pose optimization...")
        for batch_start in tqdm(
            range(0, num_frames, self._batch_size),
            desc="Initial pose optimization batches",
            disable=disable_inner_message,
        ):
            batch_end = min(batch_start + self._batch_size, num_frames)

            target_verts_batch = target_vertices[batch_start:batch_end]
            target_edge_vecs = (
                target_verts_batch[:, self._smpl_edges[:, 1], :]
                - target_verts_batch[:, self._smpl_edges[:, 0], :]
            )

            optimizable_parameters = [
                ["global_orient"],
                [
                    "global_orient",
                    "body_pose",
                    "betas",
                    "expression",
                ],
                [
                    "global_orient",
                    "body_pose",
                    "betas",
                    "expression",
                    "left_hand_pose",
                    "right_hand_pose",
                ],
            ]
            coarse_stage_iterations = iterations[0]
            for op, it in zip(optimizable_parameters, coarse_stage_iterations):
                optimizer = torch.optim.Adam(
                    [variables[p] for p in op if p in variables], lr=learning_rates[0]
                )
                for _ in range(it):
                    self._optimize_one_batch(
                        batch_start,
                        batch_end,
                        variables,
                        target_edge_vecs,
                        target_verts_batch,
                        optimizer,
                    )

            # Compute the initial global translation for each frame.
            with torch.no_grad():
                batched_smpl_parameters = self._get_batched_body_model_parameters(
                    variables, batch_start, batch_end
                )
                smpl_verts = self._smpl_model(**batched_smpl_parameters).vertices
                variables["transl"][batch_start:batch_end] += (
                    (target_verts_batch - smpl_verts).mean(dim=1).detach()
                )
        variables["transl"].requires_grad_()

        # Optimize all parameters (including shape parameters betas)
        if not disable_inner_message:
            logger.info("Optimize all parameters...")
        optimizer = torch.optim.Adam(
            [v for k, v in variables.items() if k != "lbs_model_params"],
            lr=learning_rates[1],
        )
        fine_stage_iterations = iterations[1]
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=[fine_stage_iterations // 3, fine_stage_iterations // 3 * 2],
            gamma=0.1,
        )
        for epoch_id in tqdm(
            range(fine_stage_iterations),
            desc="Optimize all parameters in batches",
            disable=disable_inner_message,
        ):
            for batch_start in range(0, num_frames, self._batch_size):
                batch_end = min(batch_start + self._batch_size, num_frames)
                target_verts_batch = target_vertices[batch_start:batch_end]
                target_edge_vecs = (
                    target_verts_batch[:, self._smpl_edges[:, 1], :]
                    - target_verts_batch[:, self._smpl_edges[:, 0], :]
                )

                edge_weight = 1.0 if epoch_id < 50 else 0
                self._optimize_one_batch(
                    batch_start,
                    batch_end,
                    variables,
                    target_edge_vecs,
                    target_verts_batch,
                    optimizer,
                    scheduler,
                    edge_weight=edge_weight,
                )

        # Return parameters as dictionary
        if single_identity:
            variables["betas"] = variables["betas"][:1].expand(num_frames, -1)
        if self._smpl_model_type == "smplx":
            return variables
        else:
            return {
                "betas": variables["betas"],
                "body_pose": variables["body_pose"],
                "global_orient": variables["global_orient"],
                "transl": variables["transl"],
            }

    def _define_trainable_variables(
        self,
        num_frames: int,
        single_identity: bool,
        known_variables: dict[str, torch.Tensor] | None = None,
        variable_initialization: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Define trainable variables for MHR to SMPL optimization."""
        if known_variables is None:
            known_variables = {}
        if variable_initialization is None:
            variable_initialization = {}

        global_orient = torch.zeros(
            num_frames, 3, device=self._device, requires_grad=True
        )
        transl = torch.zeros(num_frames, 3, device=self._device)
        body_pose_dim = 69 if self._smpl_model_type == "smpl" else 63
        body_pose = torch.zeros(
            num_frames, body_pose_dim, device=self._device, requires_grad=True
        )

        left_hand_pose = torch.zeros(
            num_frames, self._hand_pose_dim, device=self._device, requires_grad=True
        )
        right_hand_pose = torch.zeros(
            num_frames, self._hand_pose_dim, device=self._device, requires_grad=True
        )
        expression = torch.zeros(
            num_frames,
            self._smpl_model.num_expression_coeffs,
            device=self._device,
            requires_grad=True,
        )

        num_identities = 1 if single_identity else num_frames
        num_betas = self._smpl_model.num_betas
        betas = torch.zeros(
            num_identities, num_betas, device=self._device, requires_grad=True
        )

        variables = {
            "global_orient": global_orient,
            "transl": transl,
            "body_pose": body_pose,
            "betas": betas,
        }
        if self._smpl_model_type == "smplx":
            variables["left_hand_pose"] = left_hand_pose
            variables["right_hand_pose"] = right_hand_pose
            variables["expression"] = expression

        for k, v in known_variables.items():
            variables[k] = v
            variables[k].requires_grad_(False)
        for k, v in variable_initialization.items():
            if k not in known_variables:
                with torch.no_grad():
                    variables[k] = v.detach().clone().requires_grad_(True)
        return variables

    def _get_batched_body_model_parameters(
        self,
        parameter_dict: dict[str, torch.Tensor],
        batch_start: int,
        batch_end: int,
    ) -> dict[str, torch.Tensor]:
        """Get SMPL parameters for a batch of frames."""
        batched_parameter_dict = {}

        for k, v in parameter_dict.items():
            if v.shape[0] < batch_end:
                batched_parameter_dict[k] = v.expand(batch_end - batch_start, -1)
            else:
                batched_parameter_dict[k] = v[batch_start:batch_end].to(self._device)

        # For SMPLX model, we need to make sure jaw_pose, leye_pose,
        # reye_pose, left_hand_pose, right_hand_pose, and expression exist
        # and have the right batch dimension.
        if self._smpl_model_type == "smplx":
            batch_size = batch_end - batch_start
            if "jaw_pose" not in batched_parameter_dict:
                batched_parameter_dict["jaw_pose"] = torch.zeros(
                    [batch_size, 1, 3], device=self._device
                )
            if "leye_pose" not in batched_parameter_dict:
                batched_parameter_dict["leye_pose"] = torch.zeros(
                    [batch_size, 1, 3], device=self._device
                )
            if "reye_pose" not in batched_parameter_dict:
                batched_parameter_dict["reye_pose"] = torch.zeros(
                    [batch_size, 1, 3], device=self._device
                )
            hand_pose_dim = 6 if self._smpl_model.use_pca else 45
            if "left_hand_pose" not in batched_parameter_dict:
                batched_parameter_dict["left_hand_pose"] = torch.zeros(
                    [batch_size, hand_pose_dim], device=self._device
                )
            if "right_hand_pose" not in batched_parameter_dict:
                batched_parameter_dict["right_hand_pose"] = torch.zeros(
                    [batch_size, hand_pose_dim], device=self._device
                )
            expression_dim = self._smpl_model.num_expression_coeffs
            if "expression" not in batched_parameter_dict:
                batched_parameter_dict["expression"] = torch.zeros(
                    [batch_size, expression_dim], device=self._device
                )

        return batched_parameter_dict

    def _optimize_one_batch(
        self,
        batch_start: int,
        batch_end: int,
        variables: dict[str, torch.Tensor],
        target_edge_vecs: torch.Tensor,
        target_verts_batch: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        edge_weight: float | None = None,
    ) -> None:
        """Optimize one batch of SMPL model parameters against target data."""
        batched_smpl_parameters = self._get_batched_body_model_parameters(
            variables, batch_start, batch_end
        )

        # Compute SMPL vertices and edges.
        smpl_verts = self._smpl_model(**batched_smpl_parameters).vertices
        smpl_edges = (
            smpl_verts[:, self._smpl_edges[:, 1], :]
            - smpl_verts[:, self._smpl_edges[:, 0], :]
        )

        # Compute edge loss using absolute difference
        edge_loss = torch.abs(smpl_edges - target_edge_vecs).mean()

        # Compute total loss
        if edge_weight is not None:
            vertex_loss = torch.square(smpl_verts - target_verts_batch).mean()
            loss = edge_weight * edge_loss + vertex_loss
        else:
            loss = edge_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()


class MHR2SMPL:

    def __init__(
        self,
        smpl_model: smplx.SMPLX,
        mhr_in_cm: bool = False,
        batch_size: int = 256,
        device: str | None = None,
    ):
        self._DEVICE = ("cuda" if torch.cuda.is_available() else "cpu") if device is None else device

        self._smpl_model = smpl_model.to(self._DEVICE)
        if smpl_model.v_template.shape[0] == _NUM_VERTICES_SMPL:
            self.smpl_model_type = "smpl"
            self._hand_pose_dim = 0
        elif smpl_model.v_template.shape[0] == _NUM_VERTICES_SMPLX:
            self.smpl_model_type = "smplx"
            self._hand_pose_dim = 6 if smpl_model.use_pca else 45
        else:
            raise ValueError(
                f"Unsupported SMPL model type! Expected {_NUM_VERTICES_SMPL} or {_NUM_VERTICES_SMPLX} vertices, got {smpl_model.v_template.shape[0]}"
            )

        self._mhr_in_cm = mhr_in_cm

        self._batch_size = batch_size

    @cached_property
    def _smpl_edges(self) -> torch.Tensor:
        """
        Get edges tensor for SMPL model.

        Returns:
            Edges tensor for SMPL model
        """
        smpl_template_mesh = trimesh.Trimesh(
            self._smpl_model.v_template.cpu().numpy(),
            self._smpl_model.faces,
            process=False,
        )
        edges = self._to_tensor(smpl_template_mesh.edges_unique.copy()).long()
        return edges

    def __call__(
        self,
        mhr_vertices: torch.Tensor | np.ndarray,
        single_identity: bool = False,
        is_tracking: bool = False,
        return_smpl_meshes: bool = False,
        return_smpl_parameters: bool = True,
        return_smpl_vertices: bool = False,
        return_fitting_errors: bool = True,
        batch_size: int = 256,
    ) -> ConversionResult:
        """
        Convert MHR meshes or model parameters to SMPL(X) model parameters.

        Args:
            mhr_vertices: The vertex positions of the MHR model. Can be a torch tensor, numpy array or None.
            single_identity: Whether to use a single identity for all results. If True, a common identity parameters will be optimized
                for all the input MHR data. If False, each input MHR data will have its own identity parameters.
            is_tracking: Whether the input MHR data is a temporal sequence. If True, the function will use the previous frame's parameters as the initial parameters for the next frame.
            return_smpl_meshes: Whether to return the SMPL(X) meshes. If True, the function will return a list of SMPL(X) meshes.
            return_smpl_parameters: Whether to return the SMPL(X) parameters. If True, the function will return a dictionary of SMPL(X) parameters.
            return_smpl_vertices: Whether to return the SMPL(X) vertices. If True, the function will return a numpy array of SMPL(X) vertices.
            return_fitting_errors: Whether to return fitting errors. If True, the function will return errors for each frame.
            batch_size: Number of frames to process in each batch.

        Returns:
            ConversionResult containing:
                - result_meshes: List of SMPL(X) meshes (if return_smpl_meshes=True)
                - result_vertices: Numpy array of SMPL(X) vertices (if return_smpl_vertices=True)
                - result_parameters: Dictionary of SMPL(X) parameters (if return_smpl_parameters=True)
                - result_errors: Numpy array of fitting errors for each frame (if return_fitting_errors=True)
        """
        if batch_size is not None:
            self._batch_size = batch_size
        mhr_vertices = self._to_tensor(mhr_vertices)

        target_vertices = self._compute_target_vertices(mhr_vertices, "mhr2smpl")

        # For MHR to SMPL, we only support pytorch solution
        # if self._method == FittingMethod.PYTORCH:
        if True:
            fitting_parameter_results = self._m2s_fit_smpl_using_pytorch(
                target_vertices,
                single_identity,
                is_tracking,
            )
            errors = self._m2s_evaluate_conversion_error(
                fitting_parameter_results, target_vertices
            )
        else:
            raise ValueError(
                "We only support pytorch solution for MHR -> SMPL conversion!"
            )

        result_meshes = None
        smpl_vertices = None
        if return_smpl_meshes or return_smpl_vertices:
            result_meshes, smpl_vertices = self._smpl_para2mesh(
                fitting_parameter_results, return_mesh=return_smpl_meshes
            )

        return ConversionResult(
            result_meshes=result_meshes if return_smpl_meshes else None,
            result_vertices=smpl_vertices if return_smpl_vertices else None,
            result_parameters=(
                fitting_parameter_results if return_smpl_parameters else None
            ),
            result_errors=errors if return_fitting_errors else None,
        )

    def _m2s_fit_smpl_using_pytorch(
        self,
        target_vertices: torch.Tensor,
        single_identity: bool,
        is_tracking: bool,
    ) -> dict[str, torch.Tensor]:
        """
        Fit SMPL model to target vertices using PyTorch optimizer.

        Args:
            target_vertices: Target vertices in SMPL mesh topology for each frame
            single_identity: Whether to use a single identity (betas) for all frames
            is_tracking: Whether to use tracking information to initialize fitting parameters

        Returns:
            Dictionary containing fitted SMPL parameters
        """
        pytorch_solver = PyTorchSMPLFitting(
            smpl_model=self._smpl_model,
            smpl_edges=self._smpl_edges,
            smpl_model_type=self.smpl_model_type,
            hand_pose_dim=self._hand_pose_dim,
            device=self._DEVICE,
            batch_size=self._batch_size,
        )

        return pytorch_solver.fit(
            target_vertices=target_vertices,
            single_identity=single_identity,
            is_tracking=is_tracking,
        )

    def _m2s_evaluate_conversion_error(
        self,
        fitting_parameter_results: dict[str, torch.Tensor],
        target_vertices: torch.Tensor,
    ) -> np.ndarray:
        """
        Compute conversion errors in average vertex distance using batch processing.

        Args:
            fitting_parameter_results: Dictionary containing SMPL fitting results with
                                       'betas', 'body_pose', 'global_orient', 'transl', etc.
            target_vertices: Target vertices tensor in SMPL mesh topology [B, V, 3]

        Returns:
            Array of average vertex distance errors for each frame
        """
        return evaluate_model_fitting_error(
            model=self._smpl_model,
            parameters=fitting_parameter_results,
            target_vertices=target_vertices,
            batch_size=self._batch_size,
            device=self._DEVICE,
            model_type="smpl",
        )

    def _to_tensor(self, data: torch.Tensor | np.ndarray) -> torch.Tensor:
        """Convert input data to tensor on the appropriate device."""
        if isinstance(data, torch.Tensor):
            return data.float().to(self._DEVICE)
        return torch.from_numpy(data).float().to(self._DEVICE)

    def _compute_target_vertices(
        self, source_vertices: torch.Tensor, direction: str = "mhr2smpl"
    ) -> torch.Tensor:
        """
        Compute target vertices using barycentric interpolation from source vertices.

        This method performs coordinate space conversion and barycentric interpolation
        to map vertices from one mesh topology to another. It handles the coordinate
        system differences between SMPL (meters) and MHR (centimeters).

        Uses batch processing with PyTorch GPU operations for efficient computation
        while avoiding GPU memory issues.

        Args:
            source_vertices: Source vertices tensor of shape [B, V, 3] where B is batch size,
                           V is number of vertices, and 3 is spatial dimensions (x,y,z).
            direction: Direction of conversion. Must be either "smpl2mhr" or "mhr2smpl".

        Returns:
            Target vertices tensor in target mesh topology with shape [B, V_target, 3]
            where V_target is the number of vertices in the target mesh topology.

        Raises:
            ValueError: If direction is not "smpl2mhr" or "mhr2smpl".
        """
        # Load appropriate mapping
        if direction == "mhr2smpl":
            mapped_face_id, baryc_coords = self._load_surface_mapping_MHR2SMPL()
            source_faces = np.load(MHR_FACES_FILE)
        else:
            raise ValueError(
                f"Invalid direction: {direction}. Must be 'smpl2mhr' or 'mhr2smpl'"
            )

        # Convert to tensors on device
        mapped_face_id_tensor = torch.from_numpy(mapped_face_id).long().to(self._DEVICE)
        baryc_coords_tensor = torch.from_numpy(baryc_coords).float().to(self._DEVICE)
        # Expand baryc_coords to match batch dimension: [1, N, 3, 1]
        baryc_coords_tensor = baryc_coords_tensor[None, :, :, None]
        source_faces_tensor = torch.from_numpy(source_faces).long().to(self._DEVICE)

        # Handle coordinate system conversion for input
        if direction == "mhr2smpl" and self._mhr_in_cm:
            # MHR uses centimeters but SMPL uses meters
            source_vertices = (
                source_vertices * ConversionConstants.CENTIMETERS_TO_METERS
            )

        # Process in batches to avoid GPU memory issues
        num_frames = source_vertices.shape[0]
        target_num_vertices = len(mapped_face_id_tensor)

        # Pre-allocate output tensor for better memory efficiency
        target_vertices = torch.empty(
            num_frames,
            target_num_vertices,
            3,
            dtype=source_vertices.dtype,
            device=self._DEVICE,
        )

        logger.info(f"Converting meshes from {direction} with barycentric mapping...")
        disable_tqdm = len(getattr(tqdm, "_instances", [])) > 0
        for batch_start in tqdm(
            range(0, num_frames, self._batch_size), disable=disable_tqdm
        ):
            batch_end = min(batch_start + self._batch_size, num_frames)
            source_vertices_batch = source_vertices[batch_start:batch_end]

            # Batch barycentric interpolation using PyTorch
            # Get the triangles: [batch_size, N, 3, 3] where N is number of target vertices
            triangles = source_vertices_batch[
                :, source_faces_tensor[mapped_face_id_tensor], :
            ]

            # Perform batch barycentric interpolation
            # Multiply triangles by barycentric weights and sum across vertex dimension
            # triangles * baryc_expanded: [B, N, 3, 3] * [1, N, 3, 1] = [B, N, 3, 3]
            # Sum across vertex dimension (dim=2): [B, N, 3]
            # Directly assign to pre-allocated tensor instead of appending to list
            target_vertices[batch_start:batch_end] = (
                triangles * baryc_coords_tensor
            ).sum(dim=2)

        # Handle coordinate system conversion for output
        if direction == "smpl2mhr":
            # MHR uses centimeters but SMPL uses meters
            target_vertices = (
                target_vertices * ConversionConstants.METERS_TO_CENTIMETERS
            )

        return target_vertices

    @lru_cache
    def _load_surface_mapping_MHR2SMPL(self) -> tuple[np.ndarray, np.ndarray]:
        """Load MHR to SMPL/SMPLX surface mapping (cached)."""
        return self._load_surface_mapping("mhr2smpl")

    def _load_surface_mapping(self, direction: str) -> tuple[np.ndarray, np.ndarray]:
        """
        Load precomputed surface mapping data for mesh topology conversion.

        This method loads triangle correspondence and barycentric coordinates that enable
        mapping between different mesh topologies. The mapping files are precomputed
        and stored as .npz files in the package resources.

        Args:
            direction: Conversion direction ("smpl2mhr" or "mhr2smpl")

        Returns:
            Tuple containing:
                - triangle_ids: Array of triangle indices in source mesh
                - baryc_coords: Barycentric coordinates for interpolation [N, 3]

        Raises:
            ValueError: If the mapping file cannot be loaded or is not found.
        """
        return load_surface_mapping(direction, self.smpl_model_type)


def load_surface_mapping(
    direction: str, smpl_model_type: str
) -> tuple[np.ndarray, np.ndarray]:
    """Load precomputed surface mapping data for mesh topology conversion."""
    if direction == "smpl2mhr":
        raise NotImplementedError()
        # mapping_file_path = (
        #     SMPL2MHR_MAPPING_FILE
        #     if smpl_model_type == "smpl"
        #     else SMPLX2MHR_MAPPING_FILE
        # )
    elif direction == "mhr2smpl":
        mapping_file_path = (
            MHR2SMPL_MAPPING_FILE
            if smpl_model_type == "smpl"
            else MHR2SMPLX_MAPPING_FILE
        )
    else:
        raise ValueError(f"Invalid direction: {direction}")

    mapping = np.load(mapping_file_path)
    return mapping["triangle_ids"], mapping["baryc_coords"]


def evaluate_model_fitting_error(
    model: smplx.SMPLX,
    parameters: dict[str, torch.Tensor],
    target_vertices: torch.Tensor,
    batch_size: int,
    device: str,
    model_type: str = "mhr",
    parameter_preparer: Callable[
        [dict[str, torch.Tensor], int, int, str], dict[str, torch.Tensor]
    ]
    | None = None,
) -> np.ndarray:
    """Compute conversion errors in average vertex distance using batch processing.

    This is a generic error evaluation function that works with both MHR and SMPL(X)
    models. It processes frames in batches for memory efficiency and computes the
    mean vertex distance error between generated and target vertices.

    Args:
        model: The body model (MHR or SMPL(X)) to evaluate
        parameters: Dictionary containing model parameters. For MHR models, expects
            'lbs_model_params', 'identity_coeffs', and 'face_expr_coeffs'. For SMPL
            models, expects 'betas', 'body_pose', 'global_orient', 'transl', and
            optionally SMPLX-specific parameters.
        target_vertices: Target vertices tensor in model mesh topology [B, V, 3]
            where B is batch size, V is number of vertices, 3 is spatial dimensions
        batch_size: Number of frames to process in each batch for memory efficiency
        device: Device to use for computation ('cuda' or 'cpu')
        model_type: Type of model - "mhr" or "smpl" (default: "mhr")
        parameter_preparer: Optional callback function to prepare batch parameters.
            Takes (parameters, batch_start, batch_end, device) and returns a dict
            of batched parameters. If None, uses default preparation based on model_type.

    Returns:
        Array of average vertex distance errors for each frame [B]

    Example:
        >>> # For MHR model
        >>> errors = evaluate_model_fitting_error(
        ...     model=mhr_model,
        ...     parameters=fitting_results,
        ...     target_vertices=target_verts,
        ...     batch_size=256,
        ...     device="cuda",
        ...     model_type="mhr"
        ... )
        >>> # For SMPL model
        >>> errors = evaluate_model_fitting_error(
        ...     model=smpl_model,
        ...     parameters=fitting_results,
        ...     target_vertices=target_verts,
        ...     batch_size=256,
        ...     device="cuda",
        ...     model_type="smpl"
        ... )
    """
    num_frames = _get_num_frames(parameters, model_type)

    # Pre-allocate errors on GPU for efficiency
    errors = torch.zeros(num_frames, device=device, dtype=torch.float32)

    with torch.no_grad():
        # Prepare parameters if needed (e.g., concatenate LBS params)
        if model_type == "mhr" and all(
            k in parameters for k in ["rots", "transls", "pose_params"]
        ):
            _concat_mhr_lbs_model_parameters(parameters)

        # Process frames in batches for better memory efficiency
        for batch_start in range(0, num_frames, batch_size):
            batch_end = min(batch_start + batch_size, num_frames)

            # Prepare batch parameters
            if parameter_preparer is not None:
                batch_params = parameter_preparer(
                    parameters, batch_start, batch_end, device
                )
            else:
                batch_params = get_batched_parameters(
                    parameters, batch_start, batch_end, device, model_type
                )

            # Generate vertices for the batch using the appropriate model
            if model_type == "mhr":
                batch_vertices, _ = model(
                    identity_coeffs=batch_params["identity_coeffs"],
                    model_parameters=batch_params["lbs_model_params"],
                    face_expr_coeffs=batch_params["face_expr_coeffs"],
                    apply_correctives=True,
                )
            elif model_type == "smpl":
                smpl_output = model(**batch_params)
                batch_vertices = smpl_output.vertices
            else:
                raise ValueError(
                    f"Unsupported model_type: {model_type}. Must be 'mhr' or 'smpl'"
                )

            # Compute batch errors
            batch_target_vertices = target_vertices[batch_start:batch_end]
            batch_errors = torch.sqrt(
                ((batch_vertices - batch_target_vertices) ** 2).sum(-1)
            ).mean(1)
            errors[batch_start:batch_end] = batch_errors

    # Single CPU transfer at the end
    return errors.cpu().numpy()


def _get_num_frames(parameters: dict[str, torch.Tensor], model_type: str) -> int:
    """Get the number of frames from parameter dictionary.

    Args:
        parameters: Dictionary of model parameters
        model_type: Type of model - "mhr" or "smpl"

    Returns:
        Number of frames in the parameter dictionary
    """
    if model_type == "mhr":
        if "lbs_model_params" in parameters:
            return len(parameters["lbs_model_params"])
        elif "rots" in parameters:
            return len(parameters["rots"])
        else:
            raise ValueError("Cannot determine number of frames from MHR parameters")
    elif model_type == "smpl":
        return len(parameters["betas"])
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")


def get_batched_parameters(
    parameter_dict: dict[str, torch.Tensor],
    batch_start: int,
    batch_end: int,
    device: str,
    model_type: str = "mhr",
) -> dict[str, torch.Tensor]:
    """Get batched parameters for a specific range of frames.

    This is a generic parameter batching function that works with both MHR and SMPL(X) models.
    It extracts a batch slice from a parameter dictionary and handles parameter expansion
    for single-identity cases.

    Args:
        parameter_dict: Dictionary containing model parameters
        batch_start: Start index of the batch
        batch_end: End index of the batch
        device: Device to place the tensors on
        model_type: Type of model - "mhr" or "smpl" (default: "mhr")

    Returns:
        Dictionary containing batched parameters for the specified frame range
    """
    batched_parameter_dict = {}

    for k, v in parameter_dict.items():
        if v.shape[0] < batch_end:
            batched_parameter_dict[k] = v.expand(batch_end - batch_start, -1)
        else:
            batched_parameter_dict[k] = v[batch_start:batch_end].to(device)

    # For SMPLX model, ensure all required parameters exist with correct batch dimension
    if model_type == "smpl":
        batched_parameter_dict = complete_smplx_parameters(
            batched_parameter_dict, batch_end - batch_start, device
        )

    return batched_parameter_dict

def complete_smplx_parameters(
    smplx_parameters: dict[str, torch.Tensor],
    batch_size: int,
    device: str,
) -> dict[str, torch.Tensor]:
    """Complete SMPLX parameters with default values for missing keys.

    SMPLX models require additional parameters (jaw_pose, eye poses, hand poses,
    expression) that may not be present in the parameter dictionary. This function
    fills in missing parameters with zero tensors.

    Args:
        smplx_parameters: Dictionary of SMPLX parameters (may be incomplete)
        batch_size: Number of frames in the batch
        device: Device to place the tensors on

    Returns:
        Complete SMPLX parameter dictionary with all required keys
    """
    if "jaw_pose" not in smplx_parameters:
        smplx_parameters["jaw_pose"] = torch.zeros([batch_size, 1, 3], device=device)
    if "leye_pose" not in smplx_parameters:
        smplx_parameters["leye_pose"] = torch.zeros([batch_size, 1, 3], device=device)
    if "reye_pose" not in smplx_parameters:
        smplx_parameters["reye_pose"] = torch.zeros([batch_size, 1, 3], device=device)

    # Hand pose dimensions depend on PCA usage
    if "left_hand_pose" not in smplx_parameters:
        # Default to 6 dimensions (PCA mode), will be overridden if needed
        smplx_parameters["left_hand_pose"] = torch.zeros([batch_size, 6], device=device)
    if "right_hand_pose" not in smplx_parameters:
        smplx_parameters["right_hand_pose"] = torch.zeros(
            [batch_size, 6], device=device
        )

    # Expression parameters
    if "expression" not in smplx_parameters:
        # Default to 10 expression coefficients, will be overridden if needed
        smplx_parameters["expression"] = torch.zeros([batch_size, 10], device=device)

    return smplx_parameters


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    def _parse_args() -> argparse.Namespace:
        parser = argparse.ArgumentParser(
            description="Convert a directory of MHR meshes to SMPL parameters and save as .npz"
        )
        parser.add_argument(
            "--input-meshes-dir",
            required=True,
            type=Path,
            help="Directory containing per-frame MHR meshes (.ply/.obj/.glb/.stl)",
        )
        parser.add_argument(
            "--output-params-file",
            required=True,
            type=Path,
            help="Output .npz file path for SMPL parameters",
        )
        parser.add_argument(
            "--output-meshes-dir",
            type=Path,
            default=None,
            help="Optional output directory to export fitted SMPL meshes as .ply",
        )
        parser.add_argument(
            "--debug-vis-dir",
            type=Path,
            default=None,
            help="Optional directory to save per-frame fitting visualization images.",
        )
        parser.add_argument(
            "--debug-vis-max-frames",
            type=int,
            default=120,
            help="Maximum number of frames to render for debug visualization.",
        )
        parser.add_argument(
            "--debug-vis-step",
            type=int,
            default=1,
            help="Render every n-th frame for debug visualization.",
        )
        parser.add_argument(
            "--debug-vis-max-faces",
            type=int,
            default=5000,
            help="Maximum faces to render per mesh for faster debug visualization.",
        )
        parser.add_argument(
            "--debug-vis-match-scale",
            action="store_true",
            help="Match SMPL scale to input mesh bbox scale for shape-only comparison.",
        )
        parser.add_argument(
            "--smpl-model-path",
            required=True,
            type=Path,
            help="SMPL/SMPL-X model root path used by smplx.create",
        )
        parser.add_argument(
            "--smpl-model-type",
            type=str,
            default="smplx",
            choices=["smpl", "smplx"],
            help="SMPL model type",
        )
        parser.add_argument(
            "--gender",
            type=str,
            default="neutral",
            choices=["neutral", "male", "female"],
            help="Body model gender",
        )
        parser.add_argument(
            "--model-ext",
            type=str,
            default="npz",
            choices=["npz", "pkl"],
            help="SMPL model file extension",
        )
        parser.add_argument("--num-betas", type=int, default=10)
        parser.add_argument("--batch-size", type=int, default=256)
        parser.add_argument(
            "--device",
            type=str,
            default=("cuda" if torch.cuda.is_available() else "cpu"),
            help="Compute device, e.g. cuda / cuda:0 / cpu",
        )
        parser.add_argument(
            "--single-identity",
            action="store_true",
            help="Use one shared identity (betas) for all frames",
        )
        parser.add_argument(
            "--tracking",
            action="store_true",
            help="Use temporal tracking mode for long sequences",
        )
        parser.add_argument(
            "--mesh-pattern",
            type=str,
            default="*",
            help="Optional glob pattern prefix before mesh extension filtering",
        )
        parser.add_argument(
            "--mhr-in-cm",
            action="store_true",
            help="Input MHR meshes are in cm, not meters."
        )
        parser.add_argument(
            "--use-pca",
            action="store_true",
            help="Enable PCA hand pose for SMPL-X",
        )
        parser.add_argument(
            "--flat-hand-mean",
            action="store_true",
            help="Use flat hand mean for SMPL-X",
        )
        return parser.parse_args()

    def _collect_mesh_paths(mesh_dir: Path, mesh_pattern: str) -> list[Path]:
        import fnmatch
        import re

        if not mesh_dir.exists():
            raise FileNotFoundError(f"Input meshes dir not found: {mesh_dir}")

        # Preferred layout:
        # .../frames/frame_\d+/frame_\d+_mesh_000.ply
        dir_regex = re.compile(r"^frame_(\d+)$")
        file_regex = re.compile(r"^frame_(\d+)_mesh_000\.ply$")
        structured_matches: list[tuple[int, Path]] = []

        for p in mesh_dir.rglob("frame_*_mesh_000.ply"):
            if not p.is_file():
                continue
            if mesh_pattern != "*" and not fnmatch.fnmatch(p.name, mesh_pattern):
                continue

            dir_match = dir_regex.match(p.parent.name)
            file_match = file_regex.match(p.name)
            if dir_match is None or file_match is None:
                continue

            dir_frame_idx = int(dir_match.group(1))
            file_frame_idx = int(file_match.group(1))
            if dir_frame_idx != file_frame_idx:
                continue

            structured_matches.append((dir_frame_idx, p))

        if structured_matches:
            structured_matches.sort(key=lambda x: x[0])
            return [p for _, p in structured_matches]

        # Fallback: recursively collect mesh files by pattern
        extensions = (".ply", ".obj", ".stl", ".glb")
        mesh_paths = [
            p
            for p in sorted(mesh_dir.rglob(mesh_pattern))
            if p.is_file() and p.suffix.lower() in extensions
        ]
        if not mesh_paths:
            raise FileNotFoundError(
                "No mesh files found in expected layout "
                f"'.../frame_*/frame_*_mesh_000.ply' under {mesh_dir}, "
                f"and no fallback matches for pattern '{mesh_pattern}' with extensions {extensions}."
            )
        return mesh_paths

    def _load_mesh_vertices(mesh_paths: list[Path]) -> tuple[np.ndarray, np.ndarray]:
        vertices_list: list[np.ndarray] = []
        source_faces: np.ndarray | None = None
        expected_num_vertices = None
        for mesh_path in mesh_paths:
            mesh = trimesh.load(str(mesh_path), force="mesh", process=False)
            if not isinstance(mesh, trimesh.Trimesh):
                raise TypeError(f"Expected Trimesh at {mesh_path}, got {type(mesh)}")
            vertices = np.asarray(mesh.vertices, dtype=np.float32)
            faces = np.asarray(mesh.faces, dtype=np.int64)

            if expected_num_vertices is None:
                expected_num_vertices = vertices.shape[0]
            elif vertices.shape[0] != expected_num_vertices:
                raise ValueError(
                    f"Inconsistent vertex count for {mesh_path}: "
                    f"{vertices.shape[0]} vs expected {expected_num_vertices}"
                )

            if source_faces is None:
                source_faces = faces
            elif faces.shape != source_faces.shape or not np.array_equal(faces, source_faces):
                raise ValueError(
                    f"Inconsistent mesh topology at {mesh_path}. All frames must share identical faces."
                )

            vertices_list.append(vertices)

        if source_faces is None:
            raise ValueError("Failed to load source mesh faces")

        return np.stack(vertices_list, axis=0), source_faces

    def _to_numpy_parameters(parameters: dict[str, Any]) -> dict[str, np.ndarray]:
        result: dict[str, np.ndarray] = {}
        for key, value in parameters.items():
            if isinstance(value, torch.Tensor):
                result[key] = value.detach().cpu().numpy()
            else:
                result[key] = np.asarray(value)
        return result

    def _build_batched_smpl_parameters(
        parameter_dict: dict[str, torch.Tensor],
        batch_start: int,
        batch_end: int,
    ) -> dict[str, torch.Tensor]:
        batched: dict[str, torch.Tensor] = {}
        for key, value in parameter_dict.items():
            if value.shape[0] < batch_end:
                batched[key] = value.expand(batch_end - batch_start, -1)
            else:
                batched[key] = value[batch_start:batch_end].to(args.device)

        if args.smpl_model_type == "smplx":
            current_batch_size = batch_end - batch_start
            if "jaw_pose" not in batched:
                batched["jaw_pose"] = torch.zeros(
                    [current_batch_size, 1, 3], device=args.device
                )
            if "leye_pose" not in batched:
                batched["leye_pose"] = torch.zeros(
                    [current_batch_size, 1, 3], device=args.device
                )
            if "reye_pose" not in batched:
                batched["reye_pose"] = torch.zeros(
                    [current_batch_size, 1, 3], device=args.device
                )

            hand_pose_dim = 6 if smpl_model.use_pca else 45
            if "left_hand_pose" not in batched:
                batched["left_hand_pose"] = torch.zeros(
                    [current_batch_size, hand_pose_dim], device=args.device
                )
            if "right_hand_pose" not in batched:
                batched["right_hand_pose"] = torch.zeros(
                    [current_batch_size, hand_pose_dim], device=args.device
                )

            if "expression" not in batched:
                batched["expression"] = torch.zeros(
                    [current_batch_size, smpl_model.num_expression_coeffs],
                    device=args.device,
                )

        return batched

    def _export_smpl_meshes(
        parameter_dict: dict[str, torch.Tensor],
        frame_paths: list[Path],
        output_meshes_dir: Path,
        batch_size: int,
    ) -> None:
        output_meshes_dir.mkdir(parents=True, exist_ok=True)

        num_frames = len(frame_paths)
        for batch_start in tqdm(
            range(0, num_frames, batch_size),
            desc="Export SMPL meshes",
        ):
            batch_end = min(batch_start + batch_size, num_frames)
            batched_parameters = _build_batched_smpl_parameters(
                parameter_dict,
                batch_start,
                batch_end,
            )
            smpl_output = smpl_model(**batched_parameters)
            batch_vertices = smpl_output.vertices.detach().cpu().numpy()

            for local_idx in range(batch_end - batch_start):
                frame_idx = batch_start + local_idx
                frame_stem = frame_paths[frame_idx].stem
                out_mesh_path = output_meshes_dir / f"{frame_stem}_smpl.ply"
                mesh = trimesh.Trimesh(
                    vertices=batch_vertices[local_idx],
                    faces=smpl_model.faces,
                    process=False,
                )
                mesh.export(str(out_mesh_path), file_type="ply")

    def _compute_smpl_vertices_from_parameters(
        parameter_dict: dict[str, torch.Tensor],
        batch_size: int,
    ) -> np.ndarray:
        vertices_list: list[np.ndarray] = []
        num_frames = next(iter(parameter_dict.values())).shape[0]
        for batch_start in range(0, num_frames, batch_size):
            batch_end = min(batch_start + batch_size, num_frames)
            batched_parameters = _build_batched_smpl_parameters(
                parameter_dict,
                batch_start,
                batch_end,
            )
            smpl_output = smpl_model(**batched_parameters)
            vertices_list.append(smpl_output.vertices.detach().cpu().numpy())
        return np.concatenate(vertices_list, axis=0)

    def _export_target_meshes(
        target_vertices: np.ndarray,
        smpl_faces: np.ndarray,
        frame_paths: list[Path],
        output_dir: Path,
    ) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        for frame_idx, frame_path in enumerate(tqdm(frame_paths, desc="Save target meshes")):
            v = target_vertices[frame_idx]
            out_mesh_path = output_dir / f"{frame_path.stem}_target_smpl_topo.ply"
            mesh = trimesh.Trimesh(vertices=v, faces=smpl_faces, process=False)
            mesh.export(str(out_mesh_path), file_type="ply")

    def _export_zero_parameter_smpl_mesh(
        output_path: Path,
    ) -> None:
        device = args.device
        body_pose_dim = 63 if args.smpl_model_type == "smplx" else 69

        smpl_kwargs: dict[str, torch.Tensor] = {
            "betas": torch.zeros((1, int(args.num_betas)), device=device),
            "body_pose": torch.zeros((1, body_pose_dim), device=device),
            "global_orient": torch.zeros((1, 3), device=device),
            "transl": torch.zeros((1, 3), device=device),
        }

        if args.smpl_model_type == "smplx":
            hand_pose_dim = 6 if smpl_model.use_pca else 45
            smpl_kwargs["left_hand_pose"] = torch.zeros((1, hand_pose_dim), device=device)
            smpl_kwargs["right_hand_pose"] = torch.zeros((1, hand_pose_dim), device=device)
            smpl_kwargs["jaw_pose"] = torch.zeros((1, 1, 3), device=device)
            smpl_kwargs["leye_pose"] = torch.zeros((1, 1, 3), device=device)
            smpl_kwargs["reye_pose"] = torch.zeros((1, 1, 3), device=device)
            smpl_kwargs["expression"] = torch.zeros(
                (1, smpl_model.num_expression_coeffs),
                device=device,
            )

        with torch.no_grad():
            verts = smpl_model(**smpl_kwargs).vertices[0].detach().cpu().numpy()

        output_path.parent.mkdir(parents=True, exist_ok=True)
        mesh = trimesh.Trimesh(
            vertices=verts,
            faces=np.asarray(smpl_model.faces, dtype=np.int64),
            process=False,
        )
        mesh.export(str(output_path), file_type="ply")

    def _export_debug_fit_visualization(
        input_vertices: np.ndarray,
        input_faces: np.ndarray,
        target_vertices: np.ndarray,
        smpl_vertices: np.ndarray,
        smpl_faces: np.ndarray,
        frame_paths: list[Path],
        output_dir: Path,
        step: int,
        max_frames: int,
        max_faces: int,
        match_scale: bool,
    ) -> None:
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        output_dir.mkdir(parents=True, exist_ok=True)

        if max_faces > 0:
            if len(input_faces) > max_faces:
                idx = np.linspace(0, len(input_faces) - 1, max_faces, dtype=np.int64)
                input_faces_vis = input_faces[idx]
            else:
                input_faces_vis = input_faces

            if len(smpl_faces) > max_faces:
                idx = np.linspace(0, len(smpl_faces) - 1, max_faces, dtype=np.int64)
                smpl_faces_vis = smpl_faces[idx]
            else:
                smpl_faces_vis = smpl_faces
        else:
            input_faces_vis = input_faces
            smpl_faces_vis = smpl_faces

        def _set_axes_equal(ax, verts: np.ndarray) -> None:
            mins = verts.min(axis=0)
            maxs = verts.max(axis=0)
            center = (mins + maxs) / 2.0
            radius = float(np.max(maxs - mins) / 2.0)
            radius = max(radius, 1e-6)
            ax.set_xlim(center[0] - radius, center[0] + radius)
            ax.set_ylim(center[1] - radius, center[1] + radius)
            ax.set_zlim(center[2] - radius, center[2] + radius)

        step = max(1, int(step))
        render_indices = list(range(0, len(frame_paths), step))[: max(1, int(max_frames))]

        for frame_idx in tqdm(render_indices, desc="Debug fit rendering"):
            vin = input_vertices[frame_idx].copy()
            vtarget = target_vertices[frame_idx].copy()
            vsmpl = smpl_vertices[frame_idx].copy()

            if match_scale:
                in_scale = float(np.linalg.norm(vin.max(0) - vin.min(0)))
                target_scale = float(np.linalg.norm(vtarget.max(0) - vtarget.min(0)))
                smpl_scale = float(np.linalg.norm(vsmpl.max(0) - vsmpl.min(0)))
                if target_scale > 1e-8:
                    vtarget *= in_scale / target_scale
                if smpl_scale > 1e-8:
                    vsmpl *= in_scale / smpl_scale

            in_center = vin.mean(axis=0, keepdims=True)
            target_center = vtarget.mean(axis=0, keepdims=True)
            smpl_center = vsmpl.mean(axis=0, keepdims=True)
            vin -= in_center
            vtarget -= target_center
            vsmpl -= smpl_center

            fig = plt.figure(figsize=(16, 4), dpi=150)

            ax1 = fig.add_subplot(1, 4, 1, projection="3d")
            tris1 = vin[input_faces_vis]
            mesh1 = Poly3DCollection(tris1, alpha=0.95)
            mesh1.set_facecolor((0.25, 0.55, 0.95, 0.95))
            mesh1.set_edgecolor((0.1, 0.1, 0.1, 0.15))
            mesh1.set_linewidth(0.05)
            ax1.add_collection3d(mesh1)
            _set_axes_equal(ax1, vin)
            ax1.set_title("Input")
            ax1.view_init(elev=15, azim=35)
            ax1.set_axis_off()

            ax2 = fig.add_subplot(1, 4, 2, projection="3d")
            tris2 = vtarget[smpl_faces_vis]
            mesh2 = Poly3DCollection(tris2, alpha=0.95)
            mesh2.set_facecolor((0.35, 0.85, 0.35, 0.95))
            mesh2.set_edgecolor((0.1, 0.1, 0.1, 0.15))
            mesh2.set_linewidth(0.05)
            ax2.add_collection3d(mesh2)
            _set_axes_equal(ax2, vtarget)
            ax2.set_title("Target (SMPL topo)")
            ax2.view_init(elev=15, azim=35)
            ax2.set_axis_off()

            ax3 = fig.add_subplot(1, 4, 3, projection="3d")
            tris3 = vsmpl[smpl_faces_vis]
            mesh3 = Poly3DCollection(tris3, alpha=0.95)
            mesh3.set_facecolor((0.95, 0.45, 0.25, 0.95))
            mesh3.set_edgecolor((0.1, 0.1, 0.1, 0.15))
            mesh3.set_linewidth(0.05)
            ax3.add_collection3d(mesh3)
            _set_axes_equal(ax3, vsmpl)
            ax3.set_title("Fitted SMPL")
            ax3.view_init(elev=15, azim=35)
            ax3.set_axis_off()

            ax4 = fig.add_subplot(1, 4, 4, projection="3d")
            tris4_target = vtarget[smpl_faces_vis]
            tris4_smpl = vsmpl[smpl_faces_vis]
            mesh4_target = Poly3DCollection(tris4_target, alpha=0.20)
            mesh4_target.set_facecolor((0.35, 0.85, 0.35, 0.20))
            mesh4_target.set_edgecolor((0.1, 0.1, 0.1, 0.05))
            mesh4_smpl = Poly3DCollection(tris4_smpl, alpha=0.20)
            mesh4_smpl.set_facecolor((0.95, 0.35, 0.20, 0.20))
            mesh4_smpl.set_edgecolor((0.1, 0.1, 0.1, 0.05))
            ax4.add_collection3d(mesh4_target)
            ax4.add_collection3d(mesh4_smpl)
            combined = np.concatenate([vtarget, vsmpl], axis=0)
            _set_axes_equal(ax4, combined)
            ax4.set_title("Target vs Fitted")
            ax4.view_init(elev=15, azim=35)
            ax4.set_axis_off()

            fig.tight_layout()
            out_path = output_dir / f"{frame_paths[frame_idx].stem}_fit_debug.png"
            fig.savefig(out_path)
            plt.close(fig)

    args = _parse_args()

    mesh_paths = _collect_mesh_paths(args.input_meshes_dir.resolve(), args.mesh_pattern)
    mhr_vertices, input_faces = _load_mesh_vertices(mesh_paths)

    smpl_model = smplx.create(
        model_path=str(args.smpl_model_path.resolve()),
        model_type=args.smpl_model_type,
        gender=args.gender,
        ext=args.model_ext,
        num_betas=int(args.num_betas),
        use_pca=bool(args.use_pca),
        flat_hand_mean=bool(args.flat_hand_mean),
    )

    converter = MHR2SMPL(
        smpl_model=smpl_model,
        mhr_in_cm=args.mhr_in_cm,
        batch_size=int(args.batch_size),
        device=args.device,
    )

    conversion_result = converter(
        mhr_vertices=mhr_vertices,
        single_identity=bool(args.single_identity),
        is_tracking=bool(args.tracking),
        return_smpl_meshes=False,
        return_smpl_parameters=True,
        return_smpl_vertices=False,
        return_fitting_errors=False,
        batch_size=int(args.batch_size),
    )

    if conversion_result.result_parameters is None:
        raise RuntimeError("Conversion finished but result_parameters is empty")

    output_path = args.output_params_file.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    smpl_parameters = _to_numpy_parameters(conversion_result.result_parameters)
    frame_names = np.array([p.stem for p in mesh_paths], dtype=object)
    np.savez(output_path, frame_names=frame_names, **smpl_parameters)

    logger.info(
        "Saved SMPL parameters for %d meshes to %s",
        len(mesh_paths),
        output_path,
    )

    if args.output_meshes_dir is not None:
        output_meshes_dir = args.output_meshes_dir.resolve()
        _export_smpl_meshes(
            parameter_dict=conversion_result.result_parameters,
            frame_paths=mesh_paths,
            output_meshes_dir=output_meshes_dir,
            batch_size=int(args.batch_size),
        )
        logger.info(
            "Saved SMPL meshes for %d frames to %s",
            len(mesh_paths),
            output_meshes_dir,
        )

    if args.debug_vis_dir is not None:
        debug_vis_dir = args.debug_vis_dir.resolve()
        smpl_faces_np = np.asarray(smpl_model.faces, dtype=np.int64)

        # zero_smpl_mesh_path = debug_vis_dir / "zero_parameter_smpl.ply"
        # _export_zero_parameter_smpl_mesh(
        #     output_path=zero_smpl_mesh_path,
        # )

        with torch.no_grad():
            target_vertices_debug = converter._compute_target_vertices(
                converter._to_tensor(mhr_vertices),
                "mhr2smpl",
            ).detach().cpu().numpy()

        # target_mesh_dir = debug_vis_dir / "target_meshes"
        # _export_target_meshes(
        #     target_vertices=target_vertices_debug,
        #     smpl_faces=smpl_faces_np,
        #     frame_paths=mesh_paths,
        #     output_dir=target_mesh_dir,
        # )

        smpl_vertices_debug = _compute_smpl_vertices_from_parameters(
            conversion_result.result_parameters,
            batch_size=int(args.batch_size),
        )
        _export_debug_fit_visualization(
            input_vertices=mhr_vertices,
            input_faces=input_faces,
            target_vertices=target_vertices_debug,
            smpl_vertices=smpl_vertices_debug,
            smpl_faces=smpl_faces_np,
            frame_paths=mesh_paths,
            output_dir=debug_vis_dir,
            step=int(args.debug_vis_step),
            max_frames=int(args.debug_vis_max_frames),
            max_faces=int(args.debug_vis_max_faces),
            match_scale=bool(args.debug_vis_match_scale),
        )
        logger.info("Saved debug fit visualization to %s", debug_vis_dir)
