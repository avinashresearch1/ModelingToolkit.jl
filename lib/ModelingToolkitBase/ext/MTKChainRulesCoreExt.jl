module MTKChainRulesCoreExt

import ChainRulesCore
import ChainRulesCore: Tangent, ZeroTangent, NoTangent, zero_tangent, unthunk
using ModelingToolkitBase: MTKParameters, ParameterIndex, NONNUMERIC_PORTION, AbstractSystem
import ModelingToolkitBase
import ModelingToolkitBase as MTK
import SciMLStructures
import SymbolicIndexingInterface: remake_buffer
import SciMLBase: AbstractNonlinearProblem, remake

function ChainRulesCore.rrule(::typeof(MTK._static_initialization_buffer), prototype, values)
    result = MTK._static_initialization_buffer(prototype, values)
    project = ChainRulesCore.ProjectTo(values)
    function buffer_pullback(dt)
        dt = unthunk(dt)
        dvalues = dt isa ChainRulesCore.AbstractZero ? dt : project(values isa Tuple ? Tuple(dt) : dt)
        return NoTangent(), NoTangent(), dvalues
    end
    return result, buffer_pullback
end

# Positional arguments of `MTKParameters` after `tunables`, in order. `setproperties`
# (and hence every `@set!`/`SciMLStructures.replace` rebuild) lowers to this
# constructor, so the pullback has to route each buffer's cotangent back to its own
# argument — otherwise a rebuild silently zeroes every non-tunable portion.
const MTP_NONTUNABLE_FIELDS = (:initials, :discrete, :constant, :nonnumeric, :caches)

_mtp_tangent(::Nothing) = NoTangent()
_mtp_tangent(x) = x

function ChainRulesCore.rrule(::Type{MTKParameters}, tunables, args...)
    function mtp_pullback(dt)
        dt = unthunk(dt)
        # A flat cotangent carries the tunable portion only.
        if dt isa AbstractArray
            return (
                NoTangent(), dt[1:length(tunables)],
                ntuple(_ -> NoTangent(), length(args))...,
            )
        end
        dtunables = hasproperty(dt, :tunable) ? _mtp_tangent(dt.tunable) : NoTangent()
        if dtunables isa AbstractArray
            dtunables = dtunables[1:length(tunables)]
        end
        dargs = ntuple(length(args)) do i
            field = MTP_NONTUNABLE_FIELDS[i]
            # `caches` holds `add_diffcache` scratch space, which is written before it is
            # read, so nothing flows back to the buffers it was built from.
            field !== :caches && hasproperty(dt, field) ?
                _mtp_tangent(getproperty(dt, field)) : NoTangent()
        end
        return (NoTangent(), dtunables, dargs...)
    end
    return MTKParameters(tunables, args...), mtp_pullback
end

function subset_idxs(idxs, portion, template)
    return ntuple(Val(length(template))) do subi
        result = [
            Base.tail(idx.idx)
                for idx in idxs if idx.portion == portion && idx.idx[1] == subi
        ]
        if isempty(result)
            result = []
        end
        result
    end
end

selected_tangents(::NoTangent, _) = ()
selected_tangents(::ZeroTangent, _) = ZeroTangent()
function selected_tangents(
        tangents::AbstractArray{T}, idxs::Vector{Tuple{Int}}
    ) where {T <: Number}
    return selected_tangents(tangents, map(only, idxs))
end
function selected_tangents(tangents::AbstractArray{T}, idxs...) where {T <: Number}
    newtangents = copy(tangents)
    view(newtangents, idxs...) .= zero(T)
    return newtangents
end
function selected_tangents(
        tangents::AbstractVector{T}, idxs
    ) where {S <: Number, T <: AbstractArray{S}}
    newtangents = copy(tangents)
    for i in idxs
        j, k... = i
        if k == ()
            newtangents[j] = zero(newtangents[j])
        else
            newtangents[j] = selected_tangents(newtangents[j], k...)
        end
    end
    return newtangents
end
function selected_tangents(tangents::AbstractVector{T}, idxs) where {T <: AbstractArray}
    newtangents = similar(tangents, Union{T, NoTangent})
    copyto!(newtangents, tangents)
    for i in idxs
        j, k... = i
        if k == ()
            newtangents[j] = NoTangent()
        else
            newtangents[j] = selected_tangents(newtangents[j], k...)
        end
    end
    return newtangents
end
function selected_tangents(
        tangents::Union{Tangent{<:Tuple}, Tangent{T, <:Tuple}}, idxs
    ) where {T}
    return ntuple(Val(length(tangents))) do i
        selected_tangents(tangents[i], idxs[i])
    end
end

function remake_value_tangents(f, vals::Tuple, idxs)
    # Keep each tuple position inferable, including replacements with no selector.
    positions = ntuple(identity, Val(length(vals)))
    slots = map(positions) do i
        get(idxs, firstindex(idxs) + (i - 1), nothing)
    end
    return map((val, index, position) -> remake_value_tangent(f, val, index, position), vals, slots, positions)
end

function remake_value_tangents(f, vals::AbstractArray, idxs)
    positions = LinearIndices(vals)
    if vals isa MTK.StaticArray
        positions = MTK.similar_type(vals, Int)(positions)
    end
    return map(vals, positions) do val, i
        position = i - firstindex(vals) + 1
        index = get(idxs, firstindex(idxs) + (position - 1), nothing)
        remake_value_tangent(f, val, index, position)
    end
end

function remake_value_tangent(f, val, index, position)
    val === missing && return NoTangent()
    return index === nothing ? zero_tangent(val) : f(index, position, 1)
end

function remake_value_tangent(f, val, indices::Dict{Int, ParameterIndex}, position)
    val === missing && return NoTangent()
    elements = LinearIndices(val)
    first_element = firstindex(elements)
    return map(val, elements) do value, i
        element = i - first_element + 1
        index = get(indices, element, nothing)
        index === nothing ? zero_tangent(value) : f(index, position, element)
    end
end

function record_remake_write!(consumed_idxs, writers, index, position, first_element = 1)
    push!(consumed_idxs, index)
    index.portion isa SciMLStructures.Tunable || return nothing
    # Each tunable element depends only on its final write, even when selectors overlap.
    for (element, slot) in enumerate(index.idx)
        writers[slot] = (position, first_element + (element - 1))
    end
    return nothing
end

function remake_tunable_tangent(seed, idx, position, first_element, writers)
    seed isa ChainRulesCore.AbstractZero && return seed
    if idx isa Int
        tangent = seed[idx]
        return writers[idx] == (position, first_element) ? tangent : zero(tangent)
    end
    elements = LinearIndices(idx)
    start = firstindex(elements)
    return map(idx, seed[idx], elements) do slot, tangent, element
        writer = (position, first_element + (element - start))
        writers[slot] == writer ? tangent : zero(tangent)
    end
end

function mask_remake_tunables(seed, oldtunables, indices)
    mask_seed = seed isa MTK.StaticArray ? collect(seed) : seed
    tangent = selected_tangents(mask_seed, indices)
    if tangent isa AbstractArray && (seed isa MTK.StaticArray || oldtunables isa MTK.StaticArray)
        return ChainRulesCore.ProjectTo(oldtunables)(tangent)
    end
    return tangent
end

function remake_with_write_indices(indp, oldbuf, idxs, vals)
    consumed_idxs = ParameterIndex[]
    writers = Dict{Int, Tuple{Int, Int}}()
    if vals isa Union{AbstractArray, Tuple} &&
            idxs isa Union{AbstractArray{<:ParameterIndex}, Tuple{Vararg{ParameterIndex}}}
        newbuf = remake_buffer(indp, oldbuf, idxs, vals)
        if idxs isa Tuple && vals isa AbstractArray && isconcretetype(eltype(vals)) &&
                firstindex(vals) != 1
            # The generated tuple path uses vals[i], including on offset arrays.
            value_idxs = Vector{Union{Nothing, ParameterIndex}}(nothing, length(vals))
            for (i, index) in enumerate(idxs)
                position = i - firstindex(vals) + 1
                value_idxs[position] = index
                record_remake_write!(consumed_idxs, writers, index, position)
            end
            return newbuf, vals, value_idxs, consumed_idxs, writers
        end
        value_idxs = idxs isa AbstractArray ? copy(idxs) : idxs
        for (position, (index, _)) in enumerate(zip(value_idxs, vals))
            record_remake_write!(consumed_idxs, writers, index, position)
        end
        return newbuf, vals, value_idxs, consumed_idxs, writers
    end

    # The generic forward method handles symbolic precedence and can expand a
    # symbolic array into writes for individual elements. Record those actual writes.
    values = vals isa Union{AbstractArray, Tuple} ? vals : Vector{eltype(vals)}()
    value_idxs = Union{Nothing, ParameterIndex, Dict{Int, ParameterIndex}}[]
    function record_replacement(value)
        push!(value_idxs, nothing)
        # Keep the values the forward loop consumed from a single-pass iterator.
        values === vals || push!(values, value)
        return nothing
    end
    function record_write(position, index, element)
        if element === nothing
            value_idxs[position] = index
            record_remake_write!(consumed_idxs, writers, index, position)
        else
            indices = value_idxs[position]
            if indices === nothing
                indices = value_idxs[position] = Dict{Int, ParameterIndex}()
            end
            indices[element] = index
            record_remake_write!(consumed_idxs, writers, index, position, element)
        end
        return nothing
    end
    newbuf = MTK.__remake_buffer(indp, oldbuf, idxs, vals; record_replacement, record_write)
    return newbuf, values, value_idxs, consumed_idxs, writers
end

function ChainRulesCore.rrule(
        ::typeof(remake_buffer), indp, oldbuf::MTKParameters, idxs, vals
    )
    newbuf, values, value_idxs, consumed_idxs, tunable_writers = remake_with_write_indices(
        indp, oldbuf, idxs, vals
    )
    tunable_idxs = collect(keys(tunable_writers))
    initials_idxs = reduce(
        vcat, (idx.idx for idx in consumed_idxs if idx.portion isa SciMLStructures.Initials);
        init = Union{Int, AbstractVector{Int}}[]
    )
    disc_idxs = subset_idxs(consumed_idxs, SciMLStructures.Discrete(), oldbuf.discrete)
    const_idxs = subset_idxs(consumed_idxs, SciMLStructures.Constants(), oldbuf.constant)
    nn_idxs = subset_idxs(consumed_idxs, NONNUMERIC_PORTION, oldbuf.nonnumeric)

    pullback = let values = values, value_idxs = value_idxs
        function remake_buffer_pullback(buf′)
            buf′ = unthunk(buf′)
            f′ = NoTangent()
            indp′ = NoTangent()

            if buf′ isa AbstractArray
                tunable = mask_remake_tunables(buf′, oldbuf.tunable, tunable_idxs)
                initials = discrete = constant = nonnumeric = NoTangent()
                vals′ = remake_value_tangents(values, value_idxs) do i, position, element
                    i.portion isa SciMLStructures.Tunable || return ZeroTangent()
                    return remake_tunable_tangent(buf′, i.idx, position, element, tunable_writers)
                end
            else
                tunable = mask_remake_tunables(buf′.tunable, oldbuf.tunable, tunable_idxs)
                initials = selected_tangents(buf′.initials, initials_idxs)
                discrete = selected_tangents(buf′.discrete, disc_idxs)
                constant = selected_tangents(buf′.constant, const_idxs)
                nonnumeric = selected_tangents(buf′.nonnumeric, nn_idxs)
                vals′ = remake_value_tangents(values, value_idxs) do i, position, element
                    if i.portion isa SciMLStructures.Tunable
                        return remake_tunable_tangent(buf′.tunable, i.idx, position, element, tunable_writers)
                    end
                    return MTK._ducktyped_parameter_values(buf′, i)
                end
            end
            oldbuf′ = Tangent{typeof(oldbuf)}(;
                tunable, initials, discrete, constant, nonnumeric
            )
            idxs′ = NoTangent()
            return f′, indp′, oldbuf′, idxs′, vals′
        end
    end
    return newbuf, pullback
end

ChainRulesCore.@non_differentiable Base.getproperty(sys::AbstractSystem, x::Symbol)

function ModelingToolkitBase.update_initializeprob!(initprob::AbstractNonlinearProblem, prob)
    pgetter = ChainRulesCore.@ignore_derivatives MTK.get_scimlfn(prob).initialization_data.metadata.oop_reconstruct_u0_p.pgetter
    p = pgetter(prob, initprob)
    return remake(initprob; p)
end

function ChainRulesCore.rrule(siu::MTK.SetInitialUnknowns, p::MTKParameters, u0)
    p2 = copy(p)
    primal = siu(p2, u0)
    pullback = let siu = siu, p = p, otheridxs = setdiff(eachindex(p.initials), siu.idxs_in_initials)
        function __pullback(ps′)
            ps′ = unthunk(ps′)
            initials′ = selected_tangents(ps′.initials, otheridxs)
            p′ = Tangent{typeof(p)}(; tunable = ps′.tunable, initials = initials′, discrete = ps′.discrete, constant = ps′.constant, nonnumeric = ps′.nonnumeric)
            u0′ = if ps′.initials isa ZeroTangent
                ZeroTangent()
            else
                ps′.initials[siu.idxs_in_initials]
            end
            return NoTangent(), p′, u0′
        end
    end
    return primal, pullback
end

function ChainRulesCore.rrule(siu::MTK.SetInitialUnknowns, p::AbstractVector, u0)
    p2 = copy(p)
    primal = siu(p2, u0)
    pullback = let siu = siu, p = p, otheridxs = setdiff(eachindex(p), siu.idxs_in_initials)
        function __pullback(ps′)
            ps′ = unthunk(ps′)
            p′ = selected_tangents(ps′, otheridxs)
            u0′ = if ps′ isa ZeroTangent
                ZeroTangent()
            else
                ps′[siu.idxs_in_initials]
            end
            return NoTangent(), p′, u0′
        end
    end
    return primal, pullback
end

end
