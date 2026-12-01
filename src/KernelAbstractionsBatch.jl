# Workgroups apply the packed coefficients for one surface at a time.
# The x and y monomial powers come from the same per-degree table.
struct _BatchColumn{A}
    data::A
    surface::Int
end

@inline Base.getindex(column::_BatchColumn, i::Integer) =
    @inbounds column.data[i, column.surface]

struct _BatchCoefficientRows{A}
    data::A
    surface::Int
end

@inline Base.getindex(rows::_BatchCoefficientRows, i::Integer, j::Integer) =
    @inbounds rows.data[i, j, rows.surface]

@inline _is_batch_cubic(::Val{M}) where M = M === :zech || M === :ztrace

@kernel function ka_batch_y_coefficients!(y_coefficients, f_coeffs, f_exps, term_counts,
                                          cubic::Val{C}, @Const(powers), zech, leaders,
                                          half_order, order, n_leaders) where C
    thread, surface = @index(Global, NTuple)
    stride = Int64(@ndrange()[1])
    coeffs = _BatchColumn(f_coeffs, surface)
    exps = _BatchColumn(f_exps, surface)
    n_terms = @inbounds term_counts[surface]

    i = Int64(thread)
    while i <= n_leaders
        ky = @inbounds leaders[i]
        h = if C
            _zech_cubic_y_coefficients(coeffs, exps, n_terms, ky, zech, half_order, order, powers)
        else
            _zech_quartic_y_coefficients(coeffs, exps, n_terms, ky, zech, half_order, order, powers)
        end
        for j in 1:length(h)
            @inbounds y_coefficients[i, j, surface] = h[j]
        end
        i += stride
    end
end

@kernel function ka_batch_count_2d!(partials, f_coeffs, f_exps, term_counts,
                                    method, method_data, @Const(powers), zech, leaders, sizes,
                                    half_order, order, q, qn, n_leaders)
    thread, surface = @index(Global, NTuple)
    stride = Int64(@ndrange()[1])
    coeffs = _BatchColumn(f_coeffs, surface)
    exps = _BatchColumn(f_exps, surface)
    n_terms = @inbounds term_counts[surface]

    total = Int64(0)
    i = Int64(thread)
    while i <= n_leaders
        total += if _is_batch_cubic(method)
            _zech_cubic_leader_count(method, i, coeffs, exps, n_terms,
                                     zech, method_data..., half_order, order, qn, leaders, sizes, powers)
        else
            _zech_quartic_leader_count(method, i, coeffs, exps, n_terms,
                                       zech, method_data..., leaders, sizes, half_order, order, q, qn, powers)
        end
        i += stride
    end

    total = @groupreduce(+, total, Int64(0); groupsize = 128)
    if @index(Local, Linear) == 1
        group, _ = @index(Group, NTuple)
        @inbounds partials[group, surface] = total
    end
end

@kernel function ka_batch_count_3d!(partials, y_coefficients,
                                    method, method_data, @Const(powers), zech, leaders, sizes, steps, reps,
                                    half_order, order, q, qn, chunks, total_items)
    thread, surface = @index(Global, NTuple)
    stride = Int64(@ndrange()[1])
    rows = _BatchCoefficientRows(y_coefficients, surface)

    total = Int64(0)
    i = Int64(thread)
    while i <= total_items
        total += if _is_batch_cubic(method)
            _zech_cubic_chunk_count(method, i, rows, zech, leaders, sizes, steps, reps,
                                    method_data..., half_order, order, qn, chunks, powers)
        else
            _zech_quartic_chunk_count(method, i, rows, zech, method_data...,
                                      leaders, sizes, steps, reps, half_order, order, q, qn, chunks, powers)
        end
        i += stride
    end

    total = @groupreduce(+, total, Int64(0); groupsize = 128)
    if @index(Local, Linear) == 1
        group, _ = @index(Group, NTuple)
        @inbounds partials[group, surface] = total
    end
end

@kernel function ka_batch_reduce!(counts, partials_2d, partials_3d)
    thread, surface = @index(Global, NTuple)
    stride = @ndrange()[1]

    total = Int64(0)
    for group in thread:stride:size(partials_2d, 1)
        total += @inbounds partials_2d[group, surface]
    end
    for group in thread:stride:size(partials_3d, 1)
        total += @inbounds partials_3d[group, surface]
    end

    total = @groupreduce(+, total, Int64(0); groupsize = 128)
    if thread == 1
        @inbounds counts[surface] = total
    end
end
