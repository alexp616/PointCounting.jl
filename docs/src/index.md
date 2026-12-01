# PointCounting.jl

PointCounting counts projective points on surfaces defined by homogeneous
polynomials over the field with three elements. It can count the same
surface over extension fields of sizes 3, 9, 27, and so on. Use a scalar
call for one surface, or prepare reusable data to count many surfaces on a
Metal or CUDA GPU.

- [Tutorial](@ref tutorial) walks through installation and the four common
  counting tasks, from a single count to a streamed batch.
- [API reference](@ref api) lists the public types, methods, supported
  degrees and backend choices.
- [Algorithms](@ref algorithms) explains how the projective count is
  reduced to root counts and what the different methods precompute.
