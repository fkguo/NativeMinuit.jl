# SPDX-License-Identifier: LGPL-2.1-or-later

# ─────────────────────────────────────────────────────────────────────────────
# migrad_bounded.jl — bound-aware MIGRAD wrapper.
#
# Mirrors the C++ Minuit2 user-facing flow at
# reference/Minuit2_cpp/src/MnUserFcn.cxx (int→ext transform at the FCN
# call boundary) + MnUserParameterState round-tripping.
#
# Design:
#  - Public API: `migrad(cf, params::Parameters; kwargs...) -> BoundedFunctionMinimum`
#  - User FCN `cf.f` operates on EXTERNAL parameter values (the bounded
#    physical values they care about).
#  - The internal MIGRAD optimizer operates on UNBOUNDED INTERNAL values
#    via sin/sqrt transforms (transform.jl).
#  - A wrapper FCN converts internal→external before each user FCN call.
#  - The resulting MinimumState lives in internal coordinates; we
#    transform back to external for the user-visible result.
#
# Phase 1 first cut scope:
#  - Fixed parameters: respected via the `Parameters.int_of_ext`/`ext_of_int`
#    maps. The internal optimizer sees only the FREE parameters.
#  - Bounds: handled via int↔ext transforms.
#  - Covariance back-conversion: V_ext[i,j] = V_int[i,j] · dint2ext_i · dint2ext_j
#    (Jacobian product per parameter).
# ─────────────────────────────────────────────────────────────────────────────

"""
    BoundedFunctionMinimum

Result of bounded `migrad(cf, params)`. Wraps the internal
`FunctionMinimum` and exposes user-visible external values.

# Fields

- `internal::FunctionMinimum` — the MIGRAD result in internal coords.
- `params::Parameters` — the parameter metadata (bounds, fixed flags).
- `ext_values::AbstractVector{Float64}` — final external parameter values
  (length = total `n_pars`, including fixed parameters at their
  initial values).
- `ext_errors::AbstractVector{Float64}` — final external 1σ errors via
  Jacobian chain rule (length = `n_pars`; fixed params have 0).
- `ext_covariance::Union{Nothing,Matrix{Float64}}` — full
  `n_pars × n_pars` external covariance matrix (or `nothing` if
  inner MIGRAD did not produce a covariance).
- `internal_cf::CostFunction` — the int-coord-wrapped FCN used by the
  internal MIGRAD. Required for follow-up calls (MINOS, contour) that
  operate on `internal` and must consume internal coordinates — using
  the user's external `cf` there would leak coordinate frames
  (parallel-review #4 A7/B4 blocking).
"""
struct BoundedFunctionMinimum{
    F<:FunctionMinimum,
    P<:Parameters,
    V<:AbstractVector{Float64},
    E<:AbstractVector{Float64},
    C<:AbstractCostFunction,
}
    internal::F
    params::P
    ext_values::V
    ext_errors::E
    ext_covariance::Union{Nothing,Matrix{Float64}}
    # Phase F: was concretely `CostFunction`. Now `AbstractCostFunction`
    # so the AD gradient survives MIGRAD → MINOS / contour transitions
    # at the high-level Minuit / Minuit.minos! / Minuit.draw_mncontour
    # path (codex Phase F review: the low-level direct calls were already
    # AD-correct; the user-facing wrapper was silently dropping the
    # gradient through the plain `CostFunction` wrap at migrad_bounded.jl
    # construction).
    internal_cf::C
end

# Accessors mirroring iminuit-style
fval(m::BoundedFunctionMinimum) = m.internal.state.parameters.fval
edm(m::BoundedFunctionMinimum) = edm(m.internal)
nfcn(m::BoundedFunctionMinimum) = nfcn(m.internal)
is_valid(m::BoundedFunctionMinimum) = m.internal.is_valid
Base.values(m::BoundedFunctionMinimum) = m.ext_values

"""
    ext_errors(m::BoundedFunctionMinimum) -> AbstractVector{Float64}

External-coordinate 1σ errors via Jacobian chain rule.
"""
ext_errors(m::BoundedFunctionMinimum) = m.ext_errors

"""
    ext_covariance(m::BoundedFunctionMinimum) -> Union{Nothing,Matrix{Float64}}

Full external-coordinate covariance matrix, dimension n_total × n_total
with zero rows/columns for fixed parameters. Returns `nothing` if no
covariance was produced.
"""
ext_covariance(m::BoundedFunctionMinimum) = m.ext_covariance

_has_covariance_estimate(m::BoundedFunctionMinimum) =
    ext_covariance(m) !== nothing && _has_covariance_estimate(m.internal)

function _covariance_is_reliable(m::BoundedFunctionMinimum)
    cov = ext_covariance(m)
    return cov !== nothing && _covariance_is_reliable(m.internal) && all(isfinite, cov)
end

"""
    free_covariance(m::BoundedFunctionMinimum) -> Union{Nothing,Matrix{Float64}}

The free-parameter sub-block of the external covariance, dimension
n_free × n_free. Matches the C++ `MnUserParameterState::Covariance()`
shape (which omits fixed parameters entirely). Use this when
interoperating with C++ output or when fixed-parameter zero rows are
unwanted.

Parallel-review #4 D4 — the design choice was to expose the full
n_total × n_total matrix as the default for indexing convenience;
this accessor provides the C++-shape alternative on demand.
"""
function free_covariance(m::BoundedFunctionMinimum)
    cov = m.ext_covariance
    cov === nothing && return nothing
    free_idx = [params_i for params_i in 1:n_pars(m.params)
                if !is_fixed(m.params.pars[params_i])]
    return cov[free_idx, free_idx]
end

# Accessor parity with FunctionMinimum (parallel-review #4 E3).
errors(m::BoundedFunctionMinimum) = m.ext_errors
covariance(m::BoundedFunctionMinimum) = m.ext_covariance

# ─────────────────────────────────────────────────────────────────────────────
# Helper: wrap a user FCN to take internal coords and call user FCN with ext.
# ─────────────────────────────────────────────────────────────────────────────

function _wrap_fcn_internal_to_external(cf::CostFunction, params::Parameters)
    f = cf.f
    up = cf.up
    p_ref = params
    # A transform buffer belongs to one invocation. The user's objective may
    # yield or recursively evaluate this wrapper without another task writing
    # the vector it is still reading.
    # Skip the `collect(Float64, int_vec)` allocation; int_to_ext_vector!
    # accepts any AbstractVector<:Real (parallel-review #4 D6).
    scratch = _OwnedBuffer(p_ref.values)
    wrapped = let scratch = scratch, p_ref = p_ref, f = f
        function (int_vec::AbstractVector{<:Real})
            return _with_owned_buffer(scratch) do ext_full
                int_to_ext_vector!(ext_full, p_ref, int_vec)
                f(ext_full)
            end
        end
    end
    return CostFunction(wrapped, up)
end

# Bounded path with user-supplied gradient. Wraps both f and g into
# internal coords. Chain rule on the gradient is component-wise because
# the int↔ext transform per Minuit2 has no cross-parameter coupling:
#
#   g_int[i] = (∂ext_i / ∂int_i) · g_ext[ext_of_int[i]]
#            = dint2ext_value(params, i, int_val) · g_ext[ext_of_int[i]]
#
# Fixed parameters never appear in the int vector; their gradient
# components from g_ext are dropped here.
struct _BoundedGradient{G,P,B} <: Function
    g::G
    params::P
    scratch::B
    n_active::Int
end

function (g::_BoundedGradient)(int_vec::AbstractVector{<:Real})
    return _bounded_gradient(g, int_vec, nothing)
end

function _fit_gradient(g::_BoundedGradient, int_vec::Vector{Float64},
                       destination::Vector{Float64})
    return _bounded_gradient(g, int_vec, destination)
end

function _bounded_gradient(g::_BoundedGradient, int_vec, destination)
    params = g.params
    n_active = g.n_active
    return _with_owned_buffer(g.scratch) do ext_full
        int_to_ext_vector!(ext_full, params, int_vec)
        g_ext = _fit_gradient(g.g, ext_full)
        # Only an ordinary dense gradient can be read without conversion or
        # user indexing methods. The allocating path preserves those methods'
        # exception behavior and keeps results of callable invocations owned.
        g_int = if destination !== nothing && g_ext isa Vector{Float64} &&
                   length(g_ext) == length(ext_full) && g_ext !== destination
            destination
        else
            Vector{Float64}(undef, n_active)
        end
        @inbounds for int_idx in 1:n_active
            ext_idx = params.ext_of_int[int_idx]
            d = dint2ext_value(params, int_idx, Float64(int_vec[int_idx]))
            g_int[int_idx] = d * Float64(g_ext[ext_idx])
        end
        return g_int
    end
end

function _wrap_fcn_internal_to_external(cf::CostFunctionWithGradient,
                                          params::Parameters)
    f = cf.f
    g = cf.g
    up = cf.up
    p_ref = params
    n_active = n_free(params)
    # Function and gradient calls each own their transform scratch.
    scratch_f = _OwnedBuffer(p_ref.values)
    scratch_g = _OwnedBuffer(p_ref.values)
    wrapped_f = let scratch = scratch_f, p_ref = p_ref, f = f
        function (int_vec::AbstractVector{<:Real})
            return _with_owned_buffer(scratch) do ext_full
                int_to_ext_vector!(ext_full, p_ref, int_vec)
                f(ext_full)
            end
        end
    end
    wrapped_g = _BoundedGradient(g, p_ref, scratch_g, n_active)
    # The FCN call counter is FRESH per wrapped run, exactly like the
    # numerical wrapper above: the run's `FunctionMinimum.nfcn` and its
    # `maxfcn` budget are then its own calls, not the user cost function's
    # cumulative history. (Sharing the user Ref here made every analytical-
    # gradient fit report and budget cumulative counts, and made each
    # bounded MINOS probe report the whole history as its own count.)
    # `ngrad` and the non-finite tally stay shared: `m.ngrad` is a running
    # total like iminuit's, and the non-finite tally is baseline-corrected
    # per run. `check_gradient` must be forwarded — this wrap is on the path
    # EVERY `migrad!(m; grad=…)` takes, so dropping it would silently
    # re-enable the CheckGradient seed check and defeat the
    # `check_gradient=false` opt-out.
    return CostFunctionWithGradient(wrapped_f, wrapped_g, up,
                                     Ref(0), cf.ngrad, cf.n_nonfinite;
                                     check_gradient = cf.check_gradient)
end

# ─────────────────────────────────────────────────────────────────────────────
# Helper: per-internal(free)-parameter bound flags for gradient and HESSE
# step clamps. Entry `i` is `true` iff the i-th
# FREE parameter (internal index) maps to an externally-bounded parameter
# — the NativeMinuit analogue of C++ `trafo.Parameter(i).HasLimits()`. The
# bounded `migrad(cf, params)` / `hesse(m::Minuit)` paths pass the result
# as `has_limits=` so the diagonal probe step `d` is clamped at 0.5 in
# INTERNAL (transformed) coordinates — the frame the C++ clamp targets.
# Length matches the internal optimizer's parameter vector (`n_free`).
# ─────────────────────────────────────────────────────────────────────────────
function _has_limits_internal(params::Parameters)
    n_active = n_free(params)
    out = Vector{Bool}(undef, n_active)
    @inbounds for int_idx in 1:n_active
        p = params.pars[params.ext_of_int[int_idx]]
        out[int_idx] = has_lower_limit(p) || has_upper_limit(p)
    end
    return out
end

# ─────────────────────────────────────────────────────────────────────────────
# Helper: build (ext_values, ext_errors, ext_covariance) from an internal-coord
# FunctionMinimum + the Parameters describing the bound structure.
#
# Shared by `migrad(cf, params)` (Phase 1.x) and `hesse(m::Minuit)` (Phase 3).
# Both need the same int→ext transform machinery: Jacobian chain rule on the
# covariance, two-sided `Int2extError` for the bounded diagonals.
# ─────────────────────────────────────────────────────────────────────────────

function _internal_to_external_results(
    fmin_int::FunctionMinimum,
    params::Parameters,
    up::Float64,
)
    n_total  = n_pars(params)
    n_active = n_free(params)
    int_x    = fmin_int.state.parameters.x

    ext_values     = similar(params.values, Float64)
    ext_errors_vec = similar(params.values, Float64)
    fill!(ext_errors_vec, 0.0)
    ext_cov_mat    = nothing

    # Build the full external parameter vector (fixed params keep
    # their initial values; free params come from the internal state).
    @inbounds for ext_idx in 1:n_total
        par = params.pars[ext_idx]
        int_idx = params.int_of_ext[ext_idx]
        if int_idx == 0
            ext_values[ext_idx] = params.values[ext_idx]
        else
            ext_values[ext_idx] = int_to_ext_value(params, int_idx, int_x[int_idx])
        end
    end

    if has_covariance(fmin_int)
        # Read symmetrically via the Symmetric{:U} wrapper, NOT through
        # `parent(...)` (parallel-review #4 D3 blocking — using `parent`
        # gives only the upper-triangle storage; lower-triangle reads
        # return uninitialized zeros, producing an asymmetric external
        # covariance matrix).
        V_int = fmin_int.state.error.inv_hessian  # Symmetric{:U} view

        # Jacobian d(ext)/d(int) per free parameter
        dint2ext_diag = Vector{Float64}(undef, n_active)
        @inbounds for int_idx in 1:n_active
            dint2ext_diag[int_idx] = dint2ext_value(params, int_idx, int_x[int_idx])
        end

        # External covariance for the FREE parameters: C_ext = D · C_int · D
        # where D = diag(dint2ext) and C_int = 2·up·V_int (per C++; see
        # result.jl::covariance).
        c_int_scale = 2.0 * up
        # Write directly to the full external matrix. Fixed rows and columns
        # stay zero. Compute both triangles: interchanging the two Jacobian
        # factors can change the last bit of an off-diagonal entry.
        cov_full = zeros(Float64, n_total, n_total)
        @inbounds for j in 1:n_active
            ej = params.ext_of_int[j]
            for i in 1:n_active
                ei = params.ext_of_int[i]
                cov_full[ei, ej] = c_int_scale * V_int[i, j] *
                                   dint2ext_diag[i] * dint2ext_diag[j]
            end
        end

        # Set diagonal external errors. For unbounded parameters the
        # Jacobian-diagonal sqrt(cov_full[ext_idx,ext_idx]) is exact. For bounded
        # parameters near the boundary the Jacobian shrinks (the sin
        # transform's derivative goes to 0 at the limit) — use the C++
        # `Int2extError` two-sided formula instead (parallel-review #4 D5).
        @inbounds for int_idx in 1:n_active
            ext_idx = params.ext_of_int[int_idx]
            par = params.pars[ext_idx]
            if has_limits(par) || has_upper_limit(par) || has_lower_limit(par)
                kind = bound_kind(par.lower, par.upper)
                # `int2ext_error` expects the errordef-SCALED internal 1σ
                # error, i.e. √cov(i,i) = √(2·up·V_int[i,i]) — NOT the raw
                # √V_int[i,i]. C++ Minuit2 feeds exactly this:
                # `std::sqrt(2.*up*Error().InvHessian()(i,i))` at
                # `MnUserParameterState.cxx:142`. Dropping the `2·up` factor
                # under-reported every bounded χ² (up=1) error by √2.
                int_err = sqrt(max(c_int_scale * V_int[int_idx, int_idx], 0.0))
                ext_errors_vec[ext_idx] = int2ext_error(
                    kind, int_x[int_idx], int_err, par.lower, par.upper)
            else
                ext_errors_vec[ext_idx] = sqrt(max(cov_full[ext_idx, ext_idx], 0.0))
            end
        end

        ext_cov_mat = cov_full
    else
        # No covariance available — fall back to user's initial errors
        @inbounds for ext_idx in 1:n_total
            par = params.pars[ext_idx]
            ext_errors_vec[ext_idx] = is_fixed(par) ? 0.0 : par.error
        end
    end

    return ext_values, ext_errors_vec, ext_cov_mat
end

# ─────────────────────────────────────────────────────────────────────────────
# Main: bound-aware migrad
# ─────────────────────────────────────────────────────────────────────────────

"""
    migrad(cf::CostFunction, params::Parameters;
           strategy=Strategy(0), tol=0.1, maxfcn=nothing,
           prec=MachinePrecision()) -> BoundedFunctionMinimum

Bound- and fixed-parameter-aware MIGRAD. User FCN receives external
parameter values; internal MIGRAD sees only the free parameters in
internal (unbounded) coordinates.

Phase 1 first cut. Mirrors the C++ Minuit2 user flow but with the
Parameters/Transformation wired in.

# Arguments

- `cf::CostFunction` — wraps the user FCN on EXTERNAL parameter values.
- `params::Parameters` — parameter metadata: values, errors, bounds,
  fixed flags, names.

# Keyword arguments

- `strategy::Strategy=Strategy(0)` — Strategy level; 0/1/2 all supported
  (the `Minuit` front end defaults to `Strategy(1)`).
- `tol::Real=0.1` — convergence tolerance.
- `maxfcn::Union{Integer,Nothing}=nothing` — defaults to the standard
  `200 + 100·n + 5·n²` where n is the number of free parameters.
- `prec::MachinePrecision`.

# Returns

[`BoundedFunctionMinimum`](@ref) with `.ext_values` and `.ext_errors`
in EXTERNAL coordinates.
"""
function migrad(
    cf::CostFunction,
    params::Parameters;
    strategy::Strategy = Strategy(0),
    tol::Real = 0.1,
    maxfcn::Union{Integer,Nothing} = nothing,
    prec::MachinePrecision = MachinePrecision(),
    threaded_gradient::Bool = false,
    verify_threading::Bool = threaded_gradient,
    prior_cov::Union{Nothing,AbstractMatrix{<:Real}} = nothing,
    print_level::Integer = 0,
    warn_nonfinite::Bool = true,
)
    n_total = n_pars(params)
    n_active = n_free(params)
    n_active > 0 ||
        throw(ArgumentError("migrad needs at least one free parameter"))

    # Initial internal values + errors via the C++-faithful Taylor/
    # two-sided transformations (parameters.jl initial_int_*).
    int_vals = initial_int_values(params)
    int_errs = initial_int_errors(params)

    # Wrap the user FCN to accept internal coords
    cf_internal = _wrap_fcn_internal_to_external(cf, params)

    # Run internal MIGRAD. `prior_cov` (when supplied) is already in
    # INTERNAL coordinates — callers (e.g. `migrad!` retry loop) extract
    # it from a prior `bfm.internal.state.error.inv_hessian`, which the
    # internal MIGRAD produced. No further coordinate transform needed.
    # P6: `warn_nonfinite` is forwarded — the inner low-level migrad owns
    # the single end-of-run warning; `migrad!`'s retry loop passes
    # `false` and emits its own aggregate warning instead.
    fmin_int = migrad(cf_internal, int_vals, int_errs;
                       strategy = strategy, tol = tol, maxfcn = maxfcn,
                       prec = prec,
                       threaded_gradient = threaded_gradient,
                       verify_threading = verify_threading,
                       prior_cov = prior_cov,
                       has_limits = _has_limits_internal(params),
                       print_level = print_level,
                       warn_nonfinite = warn_nonfinite)

    # ── Convert internal results back to external ────────────────
    ext_values, ext_errors_vec, ext_cov_mat =
        _internal_to_external_results(fmin_int, params, cf.up)

    return BoundedFunctionMinimum(
        fmin_int, params, ext_values, ext_errors_vec, ext_cov_mat,
        cf_internal,
    )
end

"""
    migrad(cf::CostFunctionWithGradient, params::Parameters; ...) ->
        BoundedFunctionMinimum

AD-aware bounded MIGRAD. The user FCN + gradient operate on EXTERNAL
parameters; this overload threads the int↔ext chain rule into the
gradient before handing both to the unbounded `migrad(cf::CFwG, ...)`
path. The 5-10× FCN-call savings of analytical gradients carry through
to bounded fits.

Phase F: previously this stored a *plain* `CostFunction` view of the
internal FCN in `BoundedFunctionMinimum.internal_cf`, which dropped the
analytical gradient on follow-up MINOS / contour calls — codex review
caught the regression. The internal CF is now stored as the FULL
`CostFunctionWithGradient` so the AD path survives MIGRAD → MINOS /
contour transitions (the downstream `function_cross[_multi]` / `minos`
/ `contour_exact` signatures already accept `AbstractCostFunction`).
"""
function migrad(
    cf::CostFunctionWithGradient,
    params::Parameters;
    strategy::Strategy = Strategy(0),
    tol::Real = 0.1,
    maxfcn::Union{Integer,Nothing} = nothing,
    prec::MachinePrecision = MachinePrecision(),
    threaded_gradient::Bool = false,
    verify_threading::Bool = false,
    prior_cov::Union{Nothing,AbstractMatrix{<:Real}} = nothing,
    print_level::Integer = 0,
    warn_nonfinite::Bool = true,
)
    n_total = n_pars(params)
    n_active = n_free(params)
    n_active > 0 ||
        throw(ArgumentError("migrad needs at least one free parameter"))

    int_vals = initial_int_values(params)
    int_errs = initial_int_errors(params)

    cf_internal_grad = _wrap_fcn_internal_to_external(cf, params)

    # Internal MIGRAD dispatches to the CFwG path → uses analytical gradient.
    # threaded_gradient + verify_threading are no-ops for AD path but
    # accepted for API symmetry. `prior_cov` is in INTERNAL coordinates
    # (see plain-CF overload comment above). `warn_nonfinite`: see the
    # plain-CF overload — single warning owned by the inner migrad.
    fmin_int = migrad(cf_internal_grad, int_vals, int_errs;
                       strategy = strategy, tol = tol, maxfcn = maxfcn,
                       prec = prec,
                       threaded_gradient = threaded_gradient,
                       verify_threading = verify_threading,
                       prior_cov = prior_cov,
                       has_limits = _has_limits_internal(params),
                       print_level = print_level,
                       warn_nonfinite = warn_nonfinite)

    ext_values, ext_errors_vec, ext_cov_mat =
        _internal_to_external_results(fmin_int, params, cf.up)

    return BoundedFunctionMinimum(
        fmin_int, params, ext_values, ext_errors_vec, ext_cov_mat,
        cf_internal_grad,
    )
end

# ─────────────────────────────────────────────────────────────────────────────
# Pretty printing
# ─────────────────────────────────────────────────────────────────────────────

function Base.show(io::IO, ::MIME"text/plain", m::BoundedFunctionMinimum)
    println(io, "NativeMinuit BoundedFunctionMinimum")
    println(io, "  valid:   ", is_valid(m))
    println(io, "  fval:    ", fval(m))
    edm_value = _reported_edm(m.internal)
    println(io, "  edm:     ", edm_value === nothing ? "—" : edm_value)
    println(io, "  edm status: ", _edm_check(m.internal).label)
    println(io, "  nfcn:    ", nfcn(m))
    cov = if ext_covariance(m) === nothing
        "unavailable"
    elseif _covariance_is_reliable(m)
        "accurate"
    else
        "unreliable"
    end
    println(io, "  covariance: ", cov)
    println(io, "  parameters (external):")
    has_errors = _has_covariance_estimate(m)
    for ext_idx in 1:n_pars(m.params)
        par = m.params.pars[ext_idx]
        val = m.ext_values[ext_idx]
        err = m.ext_errors[ext_idx]
        fixed_tag = is_fixed(par) ? "  [FIXED]" : ""
        bounds = if has_lower_limit(par) && has_upper_limit(par)
            "  [$(par.lower), $(par.upper)]"
        elseif has_upper_limit(par)
            "  (-∞, $(par.upper)]"
        elseif has_lower_limit(par)
            "  [$(par.lower), ∞)"
        else
            ""
        end
        if is_fixed(par) || !has_errors || !isfinite(err) || err <= 0
            println(io, "    [", ext_idx, "] ", par.name, " = ", val,
                    fixed_tag, bounds)
        else
            println(io, "    [", ext_idx, "] ", par.name, " = ", val,
                    " ± ", err, bounds)
        end
    end
end

Base.show(io::IO, m::BoundedFunctionMinimum) =
    print(io, "BoundedFunctionMinimum(fval=", fval(m),
              ", valid=", is_valid(m), ", n=", n_pars(m.params), ")")
