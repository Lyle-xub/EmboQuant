"""Adaptive Multi-Slice Vec-LUT; independent of the ternary format."""
from .packed import MoBiPackedWeights, pack_mobislices, unpack_mobislices
from .reference import reference_mobislice_mm, lut_reference_mm, dequantize
from .api import amv_lut_mm, direct_mobislice_mm, PreparedAMV
from .router import router_scores_to_mask, OfficialRouterAdapter, RoutedAMV, route_statistics
from ._ext import native_mobislice_mm
from .n50_backend import PreparedN50AMV,PreparedN50W8,RoutedN50W8
from .chunk_precision import (ChunkPrecisionController, ChunkPrecisionPlan,
                              PreviousChunkPrecisionPredictor, smallest_acceptable_depth)
from .chunk_lut import PreparedChunkVecLUT, PreparedChunkFusedVecLUT, ChunkVecLUTLayer
from .chunk_lut import PreparedChunkFusedOptimized, PreparedChunkFusedTuned, PreparedChunkOfficialFused
from .chunk_lut import PreparedChunkOfficialStreamed
from .chunk_runtime import ChunkInferenceSession, ChunkLUTLinear, PI05ChunkContext
