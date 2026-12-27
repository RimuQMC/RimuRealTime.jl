"""
    fubini_study_angle(overlap, norm2_v, norm2_w)

Compute the Fubini-Study distance from the `overlap` of two vectors and their squared
2-norms. See [`fubini_study_distance`](@ref).
"""
function fubini_study_angle(overlap, norm2_v, norm2_w)
    return acos(sqrt(min(abs2(overlap) / (norm2_v * norm2_w), 1)))
end

"""
    fubini_study_distance(v, w)

Compute the Fubini-Study distance
```math
D(𝐯, 𝐰) = \\arccos\\left(\\frac{|𝐯^† 𝐰|}{\\sqrt{(𝐯^† 𝐯)(𝐰^† 𝐰)}}\\right) ∈ [0, π/2].
```
Returns `NaN` if either vector has zero norm.

See also [`FubiniStudyProjector`](@ref), [`FullOverlaps`](@ref).
"""
function fubini_study_distance(v, w)
    return fubini_study_angle(dot(v, w), norm(v, 2)^2, norm(w, 2)^2)
end

"""
    fubini_study_matrix(overlaps)

Return the `Matrix` of pairwise Fubini-Study distances from the vector-vector `overlaps`
computed by [`full_overlaps`](@ref). See [`fubini_study_distance`](@ref).
"""
function fubini_study_matrix(overlaps)
    norms2 = real(diag(overlaps))
    return fubini_study_angle.(overlaps, norms2, norms2')
end

"""
    FubiniStudyProjector(reference) <: Rimu.AbstractProjector

Projector for computing the [`fubini_study_distance`](@ref) between the state vector and a
copy of the `reference` vector when used in `post_step_action`.

Usage:
```julia
post_step_strategy = Projector(fs = FubiniStudyProjector(reference))
```
See [`Rimu.PostStepStrategy`](@extref), [`Rimu.Projector`](@extref),
[`Rimu.DictVectors.AbstractProjector`](@extref).
"""
struct FubiniStudyProjector{V<:AbstractDVec} <: Rimu.AbstractProjector
    reference::V
    FubiniStudyProjector(v::V) where {V<:AbstractDVec} = new{V}(copy(v))
end

function Rimu.inner(p::FubiniStudyProjector, v::AbstractDVec)
    return fubini_study_distance(p.reference, v)
end
