module PointCounting

using Oscar
using CUDA
using KernelAbstractions
using GaloisFields
using Serialization

include("KernelAbstractionsCounting.jl")

include("GF3Arithmetic.jl")
include("GF3nPoly.jl")
include("OscarCounting.jl")
include("GPUCounting.jl")
include("GPUCountingCached.jl")
include("ZechArithmetic.jl")
include("ZechPoly.jl")
include("GPUCountingZech.jl")
include("GPUCountingZechDeg4.jl")
include("GPUCountingZechTrace.jl")
include("GPUCountingZechDeg4Table.jl")
include("KernelComputation.jl")
include("KernelAbstractionsKernels.jl")
include("KernelAbstractionsDispatch.jl")
include("PointCount.jl")
include("KernelAbstractionsBatch.jl")
include("BatchPointCount.jl")
include("PointCountPlans.jl")

export naive_point_count, oscar_naive_point_count, generate_tables, PointCountTable
export prepare_point_count_batch, batch_point_count, batch_point_counts, PointCountBatch
export prepare_cubic_plan, prepare_quartic_plan, CubicPointCountPlan, QuarticPointCountPlan
export pack_point_count_surfaces, PackedPointCountSurfaces

end
