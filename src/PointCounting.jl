module PointCounting

using Oscar
using CUDA
using GaloisFields
using Serialization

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
include("PointCount.jl")

export naive_point_count, oscar_naive_point_count, generate_tables, PointCountTable

end