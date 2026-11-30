# SPDX-License-Identifier: LGPL-2.1-or-later

# ─────────────────────────────────────────────────────────────────────────────
# minuit.jl — iminuit-style Minuit wrapper (Phase 3 first cut).
#
# Mirrors the iminuit Python API. A single mutable `Minuit` object
# bundles the CostFunction, Parameters, and lazily-computed
# FunctionMinimum + MINOS errors + contours. Methods are mutating
# (suffix `!`) to match Julia idiom while supporting iminuit-style
# property access (`m.values`, `m.errors`, etc.) via getproperty.
#
# Usage:
#
#   m = Minuit(my_fcn, [1.0, 2.0]; names = ["a", "b"],
#                                   errors = [0.1, 0.1],
#                                   limits = [(0, 10), nothing])
#   migrad!(m)
#   hesse!(m)
#   minos!(m)
#   println(m.values)        # ≈ [1.0, 2.0] for f = (x-1)² + (y-2)²
#   println(m.errors)        # external 1σ errors
#   println(m)               # pretty table with parameters + errors
# ─────────────────────────────────────────────────────────────────────────────

"""
    AbstractFit

Supertype of every NativeMinuit fit-frontend object. Currently the only
concrete subtype is [`Minuit`](@ref); the abstraction exists so that
generic user/ecosystem code can dispatch on `f::AbstractFit` (the same
way IMinuit.jl / iminuit code does — `migrad(f::AbstractFit)`,
`minos(f::AbstractFit, …)`), and so that any future alternative fit
frontend can slot in without breaking such code.

# IMinuit.jl drop-in note

IMinuit.jl exposes two concrete subtypes — `Fit` (keyword/scalar-arg
`fcn(a, b)` construction) and `ArrayFit` (vector `fcn(par)`
construction). That split is a PyCall wrapping artifact: the two need
different `PyObject` construction. NativeMinuit is native Julia and always
calls the FCN as `f(::AbstractVector)` internally (the keyword
constructor wraps `fcn(a,b)` into `x -> fcn(x...)`), so the two forms
have **no behavioural difference** after construction. We therefore
provide [`Fit`](@ref) and [`ArrayFit`](@ref) as *aliases* of `Minuit`
rather than distinct types — a type that doesn't differ in behaviour
shouldn't be a distinct type in idiomatic Julia. Code annotating
`f::Fit` / `f::ArrayFit` / `f::AbstractFit` or testing `f isa Fit`
keeps working; only code that dispatches `Fit` and `ArrayFit` to
*different* methods (rare — the split was never semantic) would need a
touch-up.
"""
abstract type AbstractFit end

"""
    Minuit(fcn, x0; names, errors, limits, fixed, up=1.0, prec=...)

iminuit-style wrapper. Constructs the underlying `CostFunction` and
`Parameters` and exposes mutating MIGRAD / HESSE / MINOS / contour
methods plus iminuit-style property access.

# Arguments

- `fcn` — the user function `f(x::AbstractVector) -> Real`.
- `x0::AbstractVector{<:Real}` — initial parameter values (external). A
  structured vector container is preserved for objective and user-gradient
  calls through ordinary `similar` allocation. The numerical core's reduced
  internal coordinates remain flat `Vector{Float64}` workspaces.

# Keyword arguments

- `names::Vector{<:AbstractString}=["x0", "x1", …, "x(n-1)"]` — parameter
  names (iminuit-style `x0, x1, …`).
- `errors::Vector{<:Real}=fill(0.1, n)` — initial step sizes.
- `limits::Vector` — per-parameter bounds. Each entry may be:
    - `nothing` for unbounded,
    - `(lo, up)` for both bounds,
    - `(nothing, up)` for upper-only,
    - `(lo, nothing)` for lower-only.
- `fixed::Vector{Bool}=fill(false, n)`.
- `up::Real=1.0` — ErrorDef. `1.0` for χ², `0.5` for NLL.
- `prec::MachinePrecision`.
- `threaded_gradient::Union{Bool,Symbol}=false` — parallelize the
  per-coordinate numerical gradient (needs `julia -t N`). `false` (default) =
  serial; `true` = force threaded, with the entry-seed comparison controlled
  by `verify_threading`. A detected mismatch raises `ThreadSafetyError`.
  `:auto` = thread when `nthreads()>1` and a seed probe passes, otherwise warn
  and use serial gradients. A completed result is memoized on the fit; an
  interrupted probe is not cached. The probe converts `ThreadSafetyError` to
  `false`; other exceptions propagate. No-op for AD (`grad=`) fits.
- `verify_threading::Bool` — for `threaded_gradient=true`, compare serial and
  threaded numerical gradients at the entry seed (default `true`). A passed
  seed probe does not prove safety for every input or task interleaving.

# Methods

- `migrad!(m; strategy, tol, maxfcn)` — run MIGRAD.
- `hesse!(m; strategy)` — refine the Hessian.
- `minos!(m, par_idx_or_name; ...)` — single-parameter MINOS.
- `minos!(m; ...)` — MINOS on all free parameters.
- `mncontour(m, par_x, par_y; numpoints)` — exact 2D confidence contour;
  `contour_grid` (FCN landscape) and `contour_ellipse` (fast ellipse) for
  the cheaper variants.

# Properties (iminuit-style)

- `m.values` — external parameter values.
- `m.errors` — external 1σ errors.
- `m.fval`, `m.edm`, `m.nfcn`, `m.valid`. `m.nfcn` counts every FCN
  evaluation spent on the current fit result — MIGRAD (with retries),
  HESSE and MINOS — like iminuit's `nfcn`; a new `migrad!` / `simplex`
  starts the count afresh.
- `m.covariance` — full external covariance matrix (`n_total × n_total`,
  zero rows and columns for fixed parameters) or `nothing`.
- `m.matrix` — IMinuit.jl's accessor: the *free-parameter block* of the
  same covariance (`n_free × n_free`). It coincides with `m.covariance`
  when no parameter is fixed. See [`matrix`](@ref) for keyword forms.
- The correlation matrix `C[i,j] = V[i,j]/√(V[i,i]·V[j,j])` is not a
  property: use [`correlation`](@ref)`(m)` or `matrix(m; correlation=true)`
  (iminuit's `m.covariance.correlation()`).
- `m.params` — the `Parameters` (name/bounds/fixed structure). Once a
  fit is cached it reflects the FIT: `m.params.pars[i].value/.error`
  equal `m.values[i]`/`m.errors[i]` (iminuit parity, issue #38);
  before any fit (or after `reset`) it holds the stored config — the
  constructor-time initial values and steps, as later edited by the
  mutators. A mutator called while a fit is cached (`fix!`,
  `set_value!`, `m.limits[i] = …`) first commits the fitted values
  into that config, so mutations between fits preserve the current
  values instead of reverting to the initial ones (issue #46).
- `m.fmin` — the underlying `BoundedFunctionMinimum` (`nothing`
  before `migrad!`).
"""
mutable struct Minuit <: AbstractFit
    # Phase F: was concretely `::CostFunction`. Now `::AbstractCostFunction`
    # so users can construct `Minuit(fcn, x0; grad=g, ...)` and have the
    # AD gradient survive the bounded MIGRAD → MINOS / contour chain.
    fcn::AbstractCostFunction
    params::Parameters
    fmin::Union{Nothing,BoundedFunctionMinimum}
    minos_errors::Dict{Int,MinosError}
    prec::MachinePrecision
    # When the user supplies `grad=...` to the constructor, the cached
    # CostFunctionWithGradient is kept here for migrad! / hesse to
    # dispatch into the AD-backed path. Shares the same `nfcn` Ref
    # as `fcn` so the call counter is consistent. `nothing` for plain
    # (no-gradient) fits.
    cfwg::Union{Nothing,CostFunctionWithGradient}
    # IMinuit.jl-compatible stored settings — read at migrad! /
    # minos! / hesse! time when not explicitly passed. Mirrors
    # iminuit's `m.strategy`, `m.tol`, `m.print_level` attributes.
    strategy::Strategy
    tol::Float64
    print_level::Int
    # Phase G: when `true`, the inner `numerical_gradient!` parallelizes
    # its `for i in 1:n` per-parameter loop via `Threads.@threads`. Requires
    # Julia started with `julia -t N`. The user FCN must be thread-safe
    # (no hidden RNG / cache / file I/O state); cf_fixed splice buffers
    # are already per-thread via Phase G.1. Default `false` (single-threaded
    # behavior identical to pre-Phase G). `:auto` adds a memoized one-shot
    # thread-safety probe (warn + serial on failure); resolved by `_use_threads`.
    threaded_gradient::Union{Bool,Symbol}
    # Phase H: when `true` AND `threaded_gradient=true`, NativeMinuit runs
    # one extra sequential+threaded gradient comparison at the seed
    # point on the first migrad call. Throws `ThreadSafetyError` if the
    # FCN's threaded gradient disagrees with the sequential one (race
    # in user code → silently wrong minimum without this check). Default
    # `true` whenever `threaded_gradient=true` — costs ~2 extra gradient
    # evaluations (negligible for the typical case where threading is
    # only enabled for expensive FCNs). Set to `false` to bypass once
    # you've confirmed thread-safety another way.
    verify_threading::Bool
    # Diagnostic: number of MIGRAD passes the last `migrad!` executed
    # (1 = single-shot / no retry; >1 = the robust retry loop ran extra
    # passes). Lets callers and tests observe the fixed-point / multi-scale
    # early-stop behavior without instrumenting FCN call counts. `0` before
    # the first `migrad!`.
    n_passes::Int
    # Number of data points behind the cost function, when known. Drives
    # the χ²/ndf + p-value line in the rich display, and is only physically
    # meaningful for a χ² fit (`errordef == 1`). `nothing` when the FCN is a
    # bare closure with no associated dataset; auto-populated by `model_fit`
    # from `Data.ndata`, and settable directly via `m.ndata = N`.
    ndata::Union{Int,Nothing}
    # Memoized `:auto` thread-safety probe result (`nothing` = not yet probed).
    # Computed once on first use by `_use_threads(m)` and reused by every later
    # gradient / MINOS / contour evaluation, so the probe never re-runs.
    _auto_threads::Base.RefValue{Union{Nothing,Bool}}
    # FCN calls spent on the current fit that are not recorded on `m.fmin`
    # itself: the other MIGRAD passes and Simplex passes of a `migrad!`
    # retry, and MINOS (`minos!`, `minos_upper`, `minos_lower`). `m.nfcn`
    # reports `nfcn(m.fmin) + this`, so it counts every evaluation of the
    # current fit like iminuit's `nfcn` (MIGRAD with retries, HESSE, MINOS).
    # Zeroed whenever a new fit result is published through `m.fmin`;
    # `migrad!` then stores its retry surplus, and HESSE preserves it since
    # it refines the same fit.
    _extra_nfcn::Base.RefValue{Int}
    # Inner constructor: defaults `_auto_threads` to an unprobed Ref and the
    # extra call counter to zero so the 13-positional-arg construction used
    # by the keyword constructors keeps working unchanged (defining any inner
    # ctor suppresses the auto-generated all-field one).
    function Minuit(fcn, params, fmin, minos_errors, prec, cfwg, strategy,
                    tol, print_level, threaded_gradient, verify_threading,
                    n_passes, ndata)
        return new(fcn, params, fmin, minos_errors, prec, cfwg, strategy, tol,
                   print_level, threaded_gradient, verify_threading, n_passes,
                   ndata, Ref{Union{Nothing,Bool}}(nothing), Ref(0))
    end
end

# IMinuit.jl drop-in aliases. In IMinuit.jl `Fit` (keyword/scalar-arg
# construction) and `ArrayFit` (vector construction) are distinct PyCall
# wrapper subtypes; in native NativeMinuit both reduce to the same `Minuit`
# (the keyword constructor wraps `fcn(a,b)` into `x -> fcn(x...)`), so
# they are aliases here, not separate types. See `AbstractFit` docs.
"""
    Fit

IMinuit.jl-compatible alias of [`Minuit`](@ref) (scalar / keyword-argument
construction in IMinuit.jl). In native NativeMinuit it is the same type as
[`Minuit`](@ref), so existing IMinuit.jl scripts that build `Fit(...)` work
unchanged. See [`AbstractFit`](@ref).
"""
const Fit = Minuit

"""
    ArrayFit

IMinuit.jl-compatible alias of [`Minuit`](@ref) (vector construction in
IMinuit.jl). In native NativeMinuit it is the same type as [`Minuit`](@ref), so
existing IMinuit.jl scripts that build `ArrayFit(...)` work unchanged. See
[`AbstractFit`](@ref).
"""
const ArrayFit = Minuit

# ── threaded_gradient policy ────────────────────────────────────────────────
# `threaded_gradient` is a 3-way switch resolved in ONE place by these helpers:
#   false (default) → serial;  true → force threaded (errors if unsafe);
#   :auto → thread iff the FCN probes thread-safe, else warn once + serial.
# `_check_threaded_gradient` validates it at construction; `_use_threads`
# resolves it to the concrete Bool handed to the numerical-gradient path.
_check_threaded_gradient(tg::Bool) = tg
function _check_threaded_gradient(tg::Symbol)
    tg === :auto || throw(ArgumentError(
        "threaded_gradient must be `true`, `false`, or `:auto`; got `:$tg`"))
    return tg
end
_check_threaded_gradient(tg) = throw(ArgumentError(
    "threaded_gradient must be `true`, `false`, or `:auto`; got `$(repr(tg))`"))

# Resolve `m`'s threaded_gradient policy (or an explicit `mode` override) into
# the concrete Bool passed downstream as `threaded_gradient`:
#   false → false (serial).
#   true  → true  (force threaded; the leaf numerical_gradient! still gates on
#           nthreads()>1 and the strict ThreadSafetyError path is preserved).
#   :auto → true iff nthreads()>1, the fit is numerical (not AD), and the FCN
#           probes thread-safe; else false. The is_thread_safe probe runs at
#           most once (memoized on m._auto_threads); the unsafe->serial
#           fallback emits a single @warn. Non-ThreadSafetyError exceptions
#           propagate; a failed probe is not memoized as a passing result.
# REVISIT: a future cost-aware :auto could thread by default based on per-FCN
# cost x n; that needs benchmarks and is intentionally not implemented now (the
# default stays false).
function _use_threads(m::Minuit, mode::Union{Bool,Symbol} = m.threaded_gradient)
    mode === false && return false
    mode === true && return true
    mode === :auto || _check_threaded_gradient(mode)   # throws on a bad Symbol
    # :auto below. AD fits compute the gradient in one call (no per-coordinate
    # loop), so threading is a no-op — skip the probe and the (misleading) warn.
    m.cfwg === nothing || return false
    # Single-threaded Julia: threading is impossible — no probe, no warning.
    Threads.nthreads() == 1 && return false
    cached = m._auto_threads[]
    if cached === nothing
        # `copy` (not a comprehension): the probe calls the RAW user FCN, so it
        # must be handed the user's own coordinate container.
        x0 = copy(_init_params(m).values)
        # Probe a fresh CostFunction view (own nfcn Ref) so the safety check's
        # FCN evaluations don't pollute the user's call counter.
        cached = is_thread_safe(CostFunction(m.fcn.f, m.fcn.up), x0)
        m._auto_threads[] = cached
        cached || @warn(
            "threaded_gradient=:auto: FCN is not thread-safe (its threaded " *
            "gradient disagrees with the serial one at the seed) — falling " *
            "back to the serial gradient. Fix the FCN's shared mutable state " *
            "(see the README thread-safety contract), or pass " *
            "threaded_gradient=true to get a ThreadSafetyError instead.")
    end
    return cached
end

function Minuit(
    fcn,
    x0::AbstractVector{<:Real};
    # IMinuit.jl / iminuit-compatible kwarg names (singular)
    name::Union{AbstractVector{<:AbstractString},AbstractVector{Symbol},Nothing} = nothing,
    error::Union{AbstractVector{<:Real},Real,Nothing} = nothing,
    # NativeMinuit-native plural forms (kept for backward compat with
    # existing tests; aliased to the singular ones above)
    names::Union{AbstractVector{<:AbstractString},Nothing} = nothing,
    errors::Union{AbstractVector{<:Real},Nothing} = nothing,
    limits::Union{AbstractVector,Nothing} = nothing,
    fixed::Union{AbstractVector{Bool},Nothing} = nothing,
    up::Real = 1.0,
    errordef::Union{Real,Nothing} = nothing,  # iminuit alias for `up`
    prec::MachinePrecision = MachinePrecision(),
    # IMinuit.jl-compatible: user-supplied gradient. Pass a callable
    # `g(x_ext) -> Vector{Float64}` (e.g. `x -> ForwardDiff.gradient(f, x)`)
    # to use analytical / AD-backed gradients instead of central-difference.
    # Typically 5-10× fewer FCN evaluations on cheap FCNs.
    grad::Union{Function,Nothing} = nothing,
    # When a `grad=` is supplied, validate it against a numerical 2-point
    # estimate at the seed and warn on disagreement (the C++ Minuit2
    # `CheckGradient` discrepancy check; MnSeedGenerator.cxx:124-144).
    # Default `true` matches C++ `FCNGradientBase::CheckGradient()`; set
    # `false` to skip the (one-time, seed) check. No-op without `grad=`.
    check_gradient::Bool = true,
    # IMinuit.jl-compatible stored settings. These become `m.strategy`,
    # `m.tol`, `m.print_level` and feed into subsequent migrad! calls
    # when not explicitly overridden.
    #
    # Default `Strategy(1)` matches the iminuit `Minuit` class default
    # (`self._strategy = MnStrategy(1)`) and C++ Minuit2's `MnStrategy()`
    # default (`SetMediumStrategy`), so a bare `migrad!(m)` is drop-in-
    # equivalent to iminuit's `m.migrad()` — for BOTH numerical and
    # analytical/AD (`grad=`) FCNs (iminuit applies strategy 1 regardless of
    # whether a gradient is supplied; the AD `seed_state` in ad_gradient.jl
    # supports all strategy levels). Strategy 1 enables the dcovar-triggered
    # inner-HESSE refinement inside `_migrad_loop`, which re-seeds the DFP
    # curvature mid-run and reaches deeper minima on stiff fits than the
    # coarse 2-cycle Strategy(0) gradient (see docs/dev/IAM_CONVERGENCE_GAP.md).
    #
    # The *low-level* `migrad(cf, …)` / `seed` / `function_cross` / `minos`
    # / `contours` entry points keep their own `Strategy(0)` defaults
    # (pinned to the C++ oracle reference data — see test_cpp_oracle.jl).
    strategy::Union{Strategy,Integer} = Strategy(1),
    tol::Real = 0.1,
    print_level::Integer = 0,
    # Phase G/I: parallel inner numerical-gradient (requires `julia -t N`).
    # `false` (default) = serial; `true` = force threaded (raises
    # `ThreadSafetyError` if the FCN is not thread-safe); `:auto` = thread iff
    # safe, else warn + serial (never throws). Default stays `false`: threading
    # only pays off for expensive FCNs at higher n, so threading by default
    # would slow the common cheap-FCN case and add probe overhead to every
    # `julia -t N` fit. `:auto` is the opt-in "thread it safely without me
    # checking" switch. Opt into `true`/`:auto` when (a) FCN > 500 ns/call,
    # (b) n ≥ 4, (c) the FCN is thread-safe (no hidden mutable state).
    threaded_gradient::Union{Bool,Symbol} = false,
    # Phase H: for `threaded_gradient=true`, auto-verify FCN thread-safety on
    # the first gradient call (default `true` when forcing threading; ~2 extra
    # gradient evaluations). Pass `false` to bypass once you've confirmed
    # safety via `NativeMinuit.is_thread_safe(cf, x0)`. No-op for `:auto` (its own
    # one-shot memoized probe) and for `false`.
    verify_threading::Bool = (threaded_gradient === true),
    # Catch-all for per-parameter `error_<name>`, `fix_<name>`, `limit_<name>`
    # kwargs in the IMinuit.jl style.
    kwargs...,
)
    Base.require_one_based_indexing(x0)
    for input in (name, names, error, errors, fixed, limits)
        input isa AbstractArray && Base.require_one_based_indexing(input)
    end
    n = length(x0)

    # Resolve names: singular > plural > default
    nm = if name !== nothing
        String.(name)
    elseif names !== nothing
        String.(names)
    else
        ["x$(i-1)" for i in 1:n]   # iminuit-style x0, x1, ...
    end

    # Resolve errors: singular > plural > default 0.1
    er_vec = if error !== nothing
        error isa Real ? fill(Float64(error), n) : Float64.(error)
    elseif errors !== nothing
        Float64.(errors)
    else
        fill(0.1, n)
    end
    fx_vec = fixed === nothing ? fill(false, n) : collect(Bool, fixed)
    lim_vec = limits === nothing ? Vector{Any}(fill(nothing, n)) : Vector{Any}(limits)

    # Apply IMinuit.jl per-parameter kwargs: `error_<pname>`, `fix_<pname>`,
    # `limit_<pname>`. The parameter name lookup is by string match against
    # the resolved `nm`.
    name_to_idx = Dict{String,Int}(s => i for (i, s) in enumerate(nm))
    up_resolved = errordef !== nothing ? Float64(errordef) : Float64(up)

    for (k, v) in kwargs
        ks = String(k)
        us = findfirst('_', ks)
        if us === nothing
            throw(ArgumentError("Minuit: unrecognized keyword `$k`"))
        end
        typ = ks[1:us-1]
        pname = ks[us+1:end]
        idx = get(name_to_idx, pname, 0)
        idx == 0 &&
            throw(ArgumentError("Minuit: kwarg `$k` references unknown parameter `$pname`"))
        if typ == "error"
            er_vec[idx] = Float64(v)
        elseif typ == "fix"
            fx_vec[idx] = Bool(v)
        elseif typ == "limit"
            lim_vec[idx] = v
        else
            throw(ArgumentError("Minuit: unrecognized keyword prefix `$typ` in `$k`"))
        end
    end

    n == length(nm) == length(er_vec) == length(fx_vec) == length(lim_vec) ||
        throw(ArgumentError("Minuit: x0/names/errors/limits/fixed length mismatch"))

    # Translate the iminuit-style limits parametrization into the
    # (lower, upper) tuple format Parameters expects (NaN = absent).
    limit_tuples = Vector{Tuple{Float64,Float64}}(undef, n)
    for i in 1:n
        lo_i, up_i = NaN, NaN
        l = lim_vec[i]
        if l !== nothing
            # `l` can be a 2-tuple, a Vector{<:Real} of length 2, or
            # (nothing, x) / (x, nothing) for one-sided.
            lo_raw, up_raw = l
            if lo_raw !== nothing && !(lo_raw isa Real && isinf(lo_raw))
                lo_i = Float64(lo_raw)
            end
            if up_raw !== nothing && !(up_raw isa Real && isinf(up_raw))
                up_i = Float64(up_raw)
            end
        end
        limit_tuples[i] = (lo_i, up_i)
    end
    params = Parameters(nm, x0, er_vec;
                         limits = limit_tuples, fixed = fx_vec,
                         prec = prec)
    cf = CostFunction(fcn, up_resolved)
    # Build cached CFwG when grad provided — share the nfcn (and P6
    # n_nonfinite) Refs so call counts are consistent across both views
    # into the user FCN.
    cfwg = grad === nothing ? nothing :
        CostFunctionWithGradient(fcn, grad, up_resolved, cf.nfcn, Ref(0),
                                 cf.n_nonfinite;
                                 check_gradient = check_gradient)
    strat = strategy isa Strategy ? strategy : Strategy(Int(strategy))
    return Minuit(cf, params, nothing, Dict{Int,MinosError}(), prec,
                  cfwg, strat, Float64(tol), Int(print_level),
                  _check_threaded_gradient(threaded_gradient),
                  Bool(verify_threading), 0, nothing)
end

# IMinuit.jl-style: named-parameter constructor where each parameter
# is given as a keyword argument by name.
#
#   m = Minuit(my_fcn; x = 1.0, y = 0.0,
#                       error_x = 0.1, error_y = 0.2,
#                       fix_x = false, limit_y = (0, 50))
#
# Parameter names are inferred from the kwargs (filtering out
# `error_*`, `fix_*`, `limit_*`, and known config kwargs). For
# Julia code with a `function f(par)` signature where `par` is a
# vector, this constructor would feed each scalar param to `f` as
# a separate argument — for that case use the `Minuit(fcn, x0)`
# vector-start constructor.
function Minuit(fcn;
                up::Real = 1.0,
                errordef::Union{Real,Nothing} = nothing,
                prec::MachinePrecision = MachinePrecision(),
                grad::Union{Function,Nothing} = nothing,
                # iminuit Minuit-class default (level 1), for numerical AND
                # AD FCNs. See the Minuit(fcn, x0) constructor for the
                # full rationale.
                strategy::Union{Strategy,Integer} = Strategy(1),
                tol::Real = 0.1,
                print_level::Integer = 0,
                threaded_gradient::Union{Bool,Symbol} = false,
                verify_threading::Bool = (threaded_gradient === true),
                # Seed-time gradient-check toggle — see the Minuit(fcn, x0)
                # constructor. Declared explicitly (not left to `kwargs...`)
                # so a `check_gradient=false` is NOT mis-parsed as a
                # parameter-value kwarg (since `false isa Real`).
                check_gradient::Bool = true,
                kwargs...)
    # Separate `error_*`, `fix_*`, `limit_*`, and meta from the
    # parameter-name kwargs.
    par_kws = Pair{Symbol,Float64}[]
    other_kws = Pair{Symbol,Any}[]
    for (k, v) in kwargs
        ks = String(k)
        us = findfirst('_', ks)
        if us !== nothing
            prefix = ks[1:us-1]
            if prefix in ("error", "fix", "limit")
                push!(other_kws, k => v)
                continue
            end
        end
        if v isa Real
            push!(par_kws, k => Float64(v))
        else
            throw(ArgumentError("Minuit: parameter kwarg `$k` must be a Real (got $(typeof(v)))"))
        end
    end
    names = [String(k) for (k, _) in par_kws]
    x0 = [v for (_, v) in par_kws]
    # Wrap the user's `fcn(par::AbstractVector)` so it's called per
    # the NativeMinuit convention. If the user's `fcn` takes positional
    # scalar args (e.g. `f(a, b, c)`), wrap with a splat.
    f_wrapped = if applicable(fcn, x0)
        fcn
    else
        x -> fcn(x...)
    end
    return Minuit(f_wrapped, x0; name = names, up = up,
                  errordef = errordef, prec = prec,
                  grad = grad, strategy = strategy, tol = tol,
                  print_level = print_level,
                  threaded_gradient = threaded_gradient,
                  verify_threading = verify_threading,
                  check_gradient = check_gradient,
                  other_kws...)
end

# IMinuit.jl-style: copy-from-another-fit constructor.
function Minuit(fcn, m::Minuit; kwargs...)
    # Use the latest values (post-MIGRAD if available) as new starting
    # point, preserving param names and bound config unless overridden.
    # Names/steps/bounds come from the raw config (`m.fmin` already supplies the
    # fitted value/error vectors directly); avoids rebuilding the fit overlay.
    cfg = _init_params(m)
    x0 = copy(cfg.values)
    x0_source = m.fmin === nothing ? cfg.values : m.fmin.ext_values
    copyto!(x0, x0_source)
    nm = [p.name for p in cfg.pars]
    er = m.fmin === nothing ? [p.error for p in cfg.pars] : m.fmin.ext_errors
    fx = [is_fixed(p) for p in cfg.pars]
    lim = Vector{Any}(undef, n_pars(cfg))
    for (i, p) in enumerate(cfg.pars)
        lo = isnan(p.lower) ? nothing : p.lower
        hi = isnan(p.upper) ? nothing : p.upper
        lim[i] = (lo === nothing && hi === nothing) ? nothing : (lo, hi)
    end
    # Splat the recovered config into the main constructor; user kwargs
    # take precedence (we put theirs LAST in the call). Carry over the
    # source m's stored strategy/tol/print_level so a `Minuit(f, m)`
    # rebuild preserves the user's tuning.
    return Minuit(fcn, x0; name = nm, error = er, fixed = fx, limits = lim,
                            up = m.fcn.up, prec = m.prec,
                            strategy = m.strategy, tol = m.tol,
                            print_level = m.print_level,
                            threaded_gradient = m.threaded_gradient,
                            verify_threading = m.verify_threading, kwargs...)
end

# ─────────────────────────────────────────────────────────────────────────────
# Mutating methods
# ─────────────────────────────────────────────────────────────────────────────

"""
    migrad!(m::Minuit; strategy=m.strategy, tol=m.tol, maxfcn=nothing,
                       iterate=5, resume=true, use_simplex=true, multistart=false,
                       threaded_gradient=m.threaded_gradient,
                       verify_threading=m.verify_threading,
                       print_level=m.print_level) -> Minuit

Run MIGRAD on `m`. Drop-in equivalent of iminuit's `m.migrad(ncall, iterate,
use_simplex)`: one MIGRAD pass at `strategy`, then iminuit's
`_robust_low_level_fit` retry — if a pass fails to validate (no-improvement /
above-max-EDM exit, see C++ `VariableMetricBuilder.cxx:278`) and the call
limit has not been reached, retry up to `iterate-1` more times, **every retry
pass at `Strategy(2)`** (iminuit: "increasing the strategy to 2 in this case
was found to be beneficial"). With `use_simplex=true` (the default, as in
iminuit) each retry first runs a plain Nelder–Mead Simplex from the failed
state (initial simplex size = that state's parameter errors), and MIGRAD then
starts from the Simplex point without a covariance, so its Strategy(2) seed
computes a full numerical Hessian. With `use_simplex=false` MIGRAD restarts
directly from the failed state and keeps its inverse Hessian (iminuit's
`MnMigrad(fcn, fm.state, MnStrategy(2))`). C++ Minuit2 itself has no retry;
the loop is iminuit's addition.

Two NativeMinuit additions on top of the iminuit loop, both documented
divergences: a fixed-point (cycle) detector stops the loop when a pass
re-converges to an already-visited `(x, fval)` (iminuit would repeat identical
passes until `iterate` is exhausted), and the published result is chosen
across passes — a valid pass is always preferred over an invalid one, and
among passes of equal validity the lowest finite `fval` wins (iminuit returns
the last pass). `m.n_passes` records how many MIGRAD passes ran.

**`multistart=true` (opt-in; a NativeMinuit extension absent from C++ Minuit2
and iminuit)** replaces the plain Simplex by a perturbed multistart for
genuinely multi-minimum landscapes (e.g. the X(3872) `J/ψρ + DD̄*` multi-dip
fit): each retry takes a Simplex hop with a geometrically growing seed step
(×1, ×2, ×4, … from the parameter error scale, capped at the physical range)
before the Strategy(2) MIGRAD, and stops once the perturbation spans every
free parameter's physical range. It does not prove the global minimum was
found (global optimization is undecidable); the defensible statement is that
it samples increasing perturbation scales up to re-convergence on a known
basin or the physical range. Through v0.7.3 this multistart was selected by
`use_simplex=true`, and the default retry re-ran MIGRAD at the user's strategy
without Simplex — see the 0.7.4 CHANGELOG entry.

`iterate=1` disables the retry loop and reproduces single-shot
C++-faithful behavior.

Updates `m.fmin`. Returns `m` for chaining. If the constructor was
given `grad=...`, dispatches into the analytical-gradient path on
every pass. `strategy` / `tol` / `print_level` / threading flags
default to whatever the user stored on `m` (settable via
`m.strategy = ...`, `m.tol = ...` or the constructor kwargs).

If a prior `m.fmin` exists, pass 1 starts from the previous converged
point (iminuit-compatible implicit resume). Pass `resume=false` to start
from the stored configuration. MINOS intervals are cleared when the new
fit is published. The stored configuration (initial
values, user step sizes — `_init_params(m)`) is NEVER mutated; the
carry-forward builds a fresh `Parameters` only for the duration of
the inner MIGRAD call. (The public `m.params` *property* reflects the
fit once converged — see the `Minuit` docstring.)
"""
function migrad!(m::Minuit;
                  strategy::Union{Strategy,Integer} = m.strategy,
                  tol::Real = m.tol,
                  maxfcn::Union{Integer,Nothing} = nothing,
                  iterate::Integer = 5,
                  resume::Bool = true,
                  use_simplex::Bool = true,
                  multistart::Bool = false,
                  threaded_gradient::Union{Bool,Symbol} = m.threaded_gradient,
                  verify_threading::Bool = m.verify_threading,
                  print_level::Integer = m.print_level)
    # Accept a bare Integer strategy (e.g. `strategy=2`) for parity with the
    # `Minuit(...)` constructor and the `m.strategy=` setter; coerce to Strategy.
    strategy = strategy isa Strategy ? strategy : Strategy(Int(strategy))
    # iminuit's `_robust_low_level_fit` requires iterate ≥ 1. iterate=1
    # disables retry (only pass 1 runs) and reproduces single-shot
    # C++-faithful behavior; iterate ≤ 0 would silently skip MIGRAD
    # entirely, so reject it to surface the user mistake.
    iterate >= 1 ||
        throw(ArgumentError("iterate must be ≥ 1, got $iterate"))

    # Resolve the 3-way `threaded_gradient` policy ONCE for this fit (and all
    # retry passes): `:auto` probes thread-safety here (memoized on `m`) and
    # falls back to serial + warn if unsafe; `true`/`false` pass through. For
    # `:auto` the strict `verify_threading` re-check is disabled (the probe is
    # the single safety gate), so MIGRAD never re-verifies per pass.
    _tg = _use_threads(m, threaded_gradient)
    _vt = threaded_gradient === :auto ? false : verify_threading

    # Pass 1: user's stored Strategy, no prior_cov. Byte-identical to
    # the pre-retry-layer single-shot path — relies on `_migrad_into!`'s
    # default `prior_cov=nothing` matching the bounded `migrad`
    # overload's default. If a future change ever introduces a
    # non-`nothing` default anywhere in this kwarg chain, the
    # `iterate=1` test in `test_minuit_retry.jl` will catch it.
    #
    # iminuit-style implicit resume: if we already converged once, carry
    # the prior ext_values forward as the new starting point. m.params
    # untouched (review BLOCKING #2 from the original `migrad!` review).
    params_to_use = resume && m.fmin !== nothing ? _build_resume_params(m) : _init_params(m)
    # Calling `_migrad_into!` through the `_erased_call` barrier (here and in
    # the retry loop) is load-bearing for performance: `_migrad_into!`'s
    # inferred return type is a 2-member union of deep existential types (the
    # cf-vs-cfwg branch), and letting that union reach this body's codegen
    # turns every use of `bfm` below — and even the call's own result
    # handling — into a union-split guarded by a runtime descent into
    # subtyping (`jl_isa` against a nested `where`-type, ~7 μs PER USE) whose
    # cost depends on the union's member order — which is not deterministic
    # across precompile runs (observed 4× fit-time swings between
    # byte-identical builds on Julia 1.12). The erased call returns a plain
    # boxed value inferred as `Any`, so each use below is a plain dynamic
    # call resolved through the method-table cache (~ns), via the
    # `_retry_*`/`_publish_fmin!` helpers which re-specialize on the concrete
    # minimum type by ordinary dispatch.
    bfm = _erased_call(_migrad_into!, m, params_to_use;
                         strategy = strategy, tol = tol, maxfcn = maxfcn,
                         threaded_gradient = _tg,
                         verify_threading = _vt,
                         print_level = print_level)

    # ── Robust retry loop ───────────────────────────────────────────────
    # iminuit 2.31.3 `_robust_low_level_fit`: after an invalid pass (and no
    # call-limit exit) every retry runs at MnStrategy(2); with `use_simplex`
    # (iminuit's default True) a plain MnSimplex is run first from the failed
    # state and the retry MIGRAD starts from the Simplex point — the Simplex
    # minimum carries no covariance, so the Strategy(2) seed computes a full
    # numerical Hessian (MnSeedGenerator.cxx:88). Without Simplex, MIGRAD
    # restarts from the failed state keeping its covariance
    # (`MnMigrad(fcn, fm.state, MnStrategy(2))` → `st.HasCovariance()` seed).
    #
    # NativeMinuit additions (documented divergences, see the docstring):
    # (a) fixed-point (cycle) detection — a pass that re-converges to an
    #     already-visited (x, fval) stops the loop (iminuit would repeat the
    #     identical pass until `iterate` is exhausted);
    # (b) the published result is the best pass: valid before invalid, then
    #     the lowest finite fval (iminuit publishes the last pass);
    # (c) `multistart=true` — the opt-in perturbed Simplex multistart
    #     (growing seed step ×1, ×2, ×4, … via `_retry_scaled_params`), which
    #     also stops when the perturbation saturates every free parameter's
    #     physical range. Not part of C++ Minuit2 or iminuit.
    #
    # Through v0.7.3 the default retry re-ran MIGRAD at the user's strategy
    # without Simplex, and the multistart was selected by `use_simplex=true`.
    # On stalled first passes (numerically noisy likelihoods) that default
    # re-produced the same stall and gave up; the iminuit flow recovers a
    # valid fit in most such cases (see the 0.7.4 CHANGELOG entry).
    #
    # We do NOT claim the global minimum is found (global optimization is
    # undecidable).
    retry_strategy = Strategy(2)
    best_bfm = bfm
    npass = 1
    # P6: aggregate non-finite FCN returns across ALL passes for the
    # single end-of-run warning (each pass's count is measured by its
    # own inner `_migrad_loop`; `_migrad_into!` suppresses the per-pass
    # warning via `warn_nonfinite = false`).
    nf_total = _nonfinite_calls(bfm)
    # Every FCN call of this invocation (all MIGRAD passes and Simplex
    # passes); the surplus over the published pass goes to `m.nfcn` below.
    total_calls = nfcn(bfm)
    local base_errs, visited
    for _pass in 2:Int(iterate)
        _retry_stop_early(bfm) && break
        if _pass == 2
            # Use the configured steps, which stay fixed across the retry
            # sequence. The fit-overlaid property reports HESSE errors.
            base_errs = _config_step_vector(_init_params(m))
            visited = Tuple{Vector{Float64},Float64}[_visited_entry(bfm)]
        end

        prior_cov = nothing
        factor = 1.0
        if multistart
            # Opt-in NativeMinuit multistart EXTENSION: a Nelder-Mead Simplex
            # hop with a geometrically-growing seed step, then re-MIGRAD at
            # Strategy(2). The post-Simplex state has no usable inverse
            # Hessian, so only its ext_values are carried forward and the
            # next MIGRAD cold-seeds (prior_cov stays nothing).
            factor = _retry_perturb_factor(_pass)
            params_pert = _retry_scaled_params(m, _build_resume_params(m, bfm),
                                               factor, base_errs)
            # P6: inner probe — never warns (the migrad! retry loop emits
            # ONE aggregate warning at the end, like the migrad passes).
            sx = simplex(m.fcn, params_pert; maxfcn = maxfcn, prec = m.prec,
                          warn_nonfinite = false)
            total_calls += nfcn(sx)
            params_next = _build_resume_params(m, sx)
        elseif use_simplex
            # iminuit default: plain Simplex from the failed state — its
            # values and its errors as they are (`MnSimplex(fcn, fm.state, 2)`
            # builds the simplex from the state's errors) — then MIGRAD from
            # the Simplex minimum. C++ builds the user state of a Simplex
            # minimum (no valid error matrix) with the final simplex extents
            # as errors (MnUserParameterState.cxx:141-153, `Dirin()`), which
            # is what NativeMinuit's Simplex result reports as `ext_errors`;
            # the retry MIGRAD seeds from them unfloored, as iminuit does.
            # iminuit hands its `tol` to the Simplex; C++ turns it into the
            # EDM goal `toler · up` floored at machine precision
            # (ModularFunctionMinimizer.cxx:175-180).
            failed = _build_resume_params(m, bfm; floor_errors = false)
            sx = simplex(m.fcn, failed; maxfcn = maxfcn, prec = m.prec,
                          minedm = max(Float64(tol) * m.fcn.up, m.prec.eps2),
                          warn_nonfinite = false)
            total_calls += nfcn(sx)
            params_next = _build_resume_params(m, sx; floor_errors = false)
        else
            # iminuit `use_simplex=False`: MIGRAD at Strategy(2) directly from
            # the failed state, keeping its inverse Hessian as the seed
            # covariance (C++ `fState = min.UserState()` → HasCovariance).
            params_next = _build_resume_params(m, bfm; floor_errors = false)
            err_prev = bfm.internal.state.error
            prior_cov = (is_available(err_prev) && is_valid(err_prev)) ?
                        Matrix(err_prev.inv_hessian) : nothing
        end

        bfm = _erased_call(_migrad_into!, m, params_next;
                             strategy = retry_strategy, tol = tol,
                             maxfcn = maxfcn,
                             threaded_gradient = _tg,
                             verify_threading = _vt,
                             print_level = print_level,
                             prior_cov = prior_cov)
        npass += 1
        total_calls += nfcn(bfm)
        nf_total += _nonfinite_calls(bfm)
        best_bfm = _retry_select_better(bfm, best_bfm)

        # Cycle detection: re-convergence to an already-catalogued basin.
        _retry_is_fixed_point(bfm, visited, base_errs) && break
        push!(visited, _visited_entry(bfm))

        # Multistart: stop once the perturbation spans every free parameter's
        # physical range (no larger meaningful hop remains).
        multistart && _retry_perturb_saturated(m, factor, base_errs) && break
    end

    _publish_fmin!(m, best_bfm)
    # Publishing zeroed the extra counter; add back the calls of this
    # invocation that the published pass does not carry (other passes,
    # Simplex), so `m.nfcn` is the invocation's total as in iminuit.
    getfield(m, :_extra_nfcn)[] = total_calls - nfcn(best_bfm)
    m.n_passes = npass
    # P6: warn ONCE at the end of the whole migrad! run (handoff F7) —
    # iminuit warns per NaN return via MnPrint (suppressed at default
    # print level); NativeMinuit reports the aggregate with the verdict.
    _warn_nonfinite_fcn(best_bfm, nf_total)
    return m
end

# ── Retry-loop accessors behind the `_erased_call` barrier ───────────────────
# `migrad!` deliberately handles each pass's BoundedFunctionMinimum as an
# opaque (type-erased) value — see the barrier comment at its first
# `_migrad_into!` call. These helpers take the minimum as an argument, so each
# call re-specializes on the concrete minimum type through ordinary dispatch
# and the field accesses inside compile statically; the driver itself never
# needs the 2-member existential union that made its per-use type checks both
# expensive and build-order-dependent.
#
# `_erased_call(f, args...; kw...)` invokes `f` with the function object
# hidden behind an inference barrier: the call site compiles as plain dynamic
# dispatch returning a boxed value inferred as `Any`, so the callee's inferred
# return-type union never appears in the caller's IR (a `::SuperType`
# assertion could not achieve this — asserting to a supertype never widens
# inference's precision, and a barrier on the RESULT still lets codegen tag
# the union before the barrier consumes it).
_erased_call(f, args...; kw...) = Base.inferencebarrier(f)(args...; kw...)
_nonfinite_calls(bfm::BoundedFunctionMinimum) = bfm.internal.n_nonfinite_calls::Int
_visited_entry(bfm::BoundedFunctionMinimum) =
    (convert(Vector{Float64}, copy(bfm.ext_values)), fval(bfm))::Tuple{Vector{Float64},Float64}
_retry_stop_early(bfm::BoundedFunctionMinimum) =
    (is_valid(bfm.internal) || bfm.internal.reached_call_limit)::Bool
_publish_fmin!(m::Minuit, bfm::BoundedFunctionMinimum) = (m.fmin = bfm; nothing)
_warn_nonfinite_fcn(bfm::BoundedFunctionMinimum, nf_total::Integer) =
    _warn_nonfinite_fcn(bfm.internal, nf_total)

# Dispatch the underlying `migrad(cf|cfwg, params; ...)` call. Used by
# `migrad!` for both pass 1 and every retry pass, sharing the cfwg-vs-cf
# branch in one place. Returns a fresh BoundedFunctionMinimum; the
# caller (migrad! retry loop) decides whether the result is final or
# just one intermediate pass. The bang reflects that the call mutates
# m's shared cf.nfcn counter via the inner MIGRAD's FCN evaluations.
function _migrad_into!(m::Minuit, params::Parameters;
                        strategy::Strategy, tol::Real,
                        maxfcn::Union{Integer,Nothing},
                        threaded_gradient::Bool,
                        verify_threading::Bool,
                        print_level::Integer,
                        prior_cov::Union{Nothing,AbstractMatrix{<:Real}} = nothing)
    # P6: `warn_nonfinite = false` — the migrad! retry loop emits ONE
    # aggregate warning at the end instead of one per pass.
    if m.cfwg !== nothing
        return migrad(m.cfwg, params;
                       strategy = strategy, tol = tol, maxfcn = maxfcn,
                       prec = m.prec,
                       threaded_gradient = threaded_gradient,
                       verify_threading = verify_threading,
                       prior_cov = prior_cov,
                       print_level = print_level,
                       warn_nonfinite = false)
    else
        return migrad(m.fcn, params;
                       strategy = strategy, tol = tol, maxfcn = maxfcn,
                       prec = m.prec,
                       threaded_gradient = threaded_gradient,
                       verify_threading = verify_threading,
                       prior_cov = prior_cov,
                       print_level = print_level,
                       warn_nonfinite = false)
    end
end

# ─────────────────────────────────────────────────────────────────────────────
# Structured-multistart retry policy (fixed-point detection + multi-scale
# Simplex perturbation). These power the `migrad!` retry loop.
# ─────────────────────────────────────────────────────────────────────────────

# Position match tolerance for fixed-point detection, as a fraction of the
# per-coordinate length scale (max of |value|, |user step|). Two converged
# points count as "the same minimum" when every free coordinate agrees to
# this fraction AND their fvals agree (below). 1% of the value/step scale is
# tighter than the spacing of physically-distinct minima yet looser than a
# minimizer's position reproducibility. This is a HEURISTIC, not a proof:
# erring tight only misses a cycle (a few extra passes — harmless); the
# growing perturbation also means a revisit at one scale does not prove a
# larger scale could not escape (see the loop comment).
const _RETRY_XTOL_REL = 1.0e-2
# fval match tolerance for "same minimum". Deliberately MUCH tighter than the
# general retry tolerance: a genuine re-convergence reproduces fval to
# ~EDM-tolerance (≈1e-6 relative for the default tol), while physically
# distinct minima differ far more. Using a small epsilon (not the coarse
# retry `tol`) avoids treating a real improvement as "the same energy".
# Floor `max(_RETRY_FTOL_ABS, _RETRY_FTOL_REL·|fj|)` keeps it sane near fj≈0.
const _RETRY_FTOL_REL = 1.0e-6
const _RETRY_FTOL_ABS = 1.0e-12
# Unbounded "physical range" = this multiple of the parameter step. The
# perturbation growth is capped here; chosen large enough that for the
# typical `iterate` ≤ 5 the iterate cap (not this ceiling) governs unbounded
# fits, while bounded fits cap at their actual span.
const _RETRY_UNBOUNDED_RANGE_MULT = 1.0e3

# Geometric perturbation factor for retry pass `p` (p ≥ 2): 1, 2, 4, 8, …
# Pass 2 reproduces the PR #8 fixed-scale hop (factor 1); each later pass
# doubles the Simplex seed step so the search reaches further out.
_retry_perturb_factor(p::Integer) = 2.0^(p - 2)

# Per-parameter physical range used to cap perturbation growth. Two-sided
# bounds → the bound span; one-sided/unbounded → a multiple of the step
# (there is no finite physical range, so we cap on the natural scale).
function _retry_param_range(p::MinuitParameter, base_err::Float64)
    if has_lower_limit(p) && has_upper_limit(p)
        return p.upper - p.lower
    end
    return _RETRY_UNBOUNDED_RANGE_MULT * max(abs(base_err), eps())
end

# Build a `Parameters` clone of `params_next` with each free parameter's
# Simplex seed step grown by `factor`, capped so the simplex initial edge
# (10·step, see `simplex`) does not exceed the parameter's physical range.
# `factor ≤ 1` returns `params_next` unchanged so pass 2 is byte-identical
# to the PR #8 fixed-scale hop. Fixed parameters and all values pass
# through untouched. NOTE: the cap is reasoned in EXTERNAL coordinates; for
# two-sided-bounded parameters the bounded `simplex` actually perturbs in
# internal (arcsin-transformed) coordinates, so the cap is an external-
# coordinate proxy — it controls the (heuristic) growth schedule, while the
# int↔ext transform independently keeps every probe inside the bounds.
function _retry_scaled_params(m::Minuit, params_next::Parameters,
                               factor::Float64, base_errs::Vector{Float64})
    factor <= 1.0 && return params_next
    n = n_pars(params_next)
    cfg = _init_params(m)
    new_pars = Vector{MinuitParameter}(undef, n)
    @inbounds for i in 1:n
        p = params_next.pars[i]
        if is_fixed(p)
            new_pars[i] = p
            continue
        end
        range_i = _retry_param_range(cfg.pars[i], base_errs[i])
        grown = p.error * factor
        # Bound GROWTH so the simplex edge (10·step) ≤ range, but never
        # shrink below the carried base step `p.error`. So `10·step ≤ range`
        # holds EXCEPT when the parameter's own step already exceeds
        # range/10 (an unusually large user step for a narrow range); there
        # the step is left at `p.error` and the bounded simplex's int↔ext
        # transform clamps any over-range probe back inside the bounds.
        step = max(min(grown, range_i / 10.0), p.error)
        new_pars[i] = MinuitParameter(p.name, p.value, step;
                                       lower = p.lower, upper = p.upper,
                                       fixed = p.fixed)
    end
    return Parameters(new_pars, params_next)
end

# True once the (external-coordinate) perturbation has spanned the physical
# range of EVERY free parameter (10·factor·base_err ≥ range): further growth
# is meaningless, so the retry loop can stop independently of the `iterate`
# cap. Uses `base_errs` (the stable user step) for a pass-invariant
# schedule. For unbounded parameters the range is
# `_RETRY_UNBOUNDED_RANGE_MULT × step`, so this only binds for bounded fits
# or very large `iterate`. For two-sided-bounded parameters this is an
# external-coordinate proxy (the simplex perturbs in internal coords); it
# is a heuristic stop, never a correctness guarantee — the best-of-passes
# selector, not this predicate, protects the published fval.
function _retry_perturb_saturated(m::Minuit, factor::Float64,
                                    base_errs::Vector{Float64})
    cfg = _init_params(m)
    @inbounds for i in 1:n_pars(cfg)
        p = cfg.pars[i]
        is_fixed(p) && continue
        range_i = _retry_param_range(p, base_errs[i])
        10.0 * factor * max(abs(base_errs[i]), eps()) < range_i && return false
    end
    return true
end

# Prefer a finite candidate, then a valid fit over an invalid one, then
# the lower objective among candidates of equal validity. A non-finite
# candidate never replaces a finite incumbent. Equal objective and validity
# retain the incumbent. The no-worse objective guarantee applies within
# equal validity; a valid fit can replace a lower but invalid candidate.
function _retry_select_better(cand::BoundedFunctionMinimum,
                               best::BoundedFunctionMinimum)
    fc = fval(cand)
    fb = fval(best)
    isfinite(fc) || return best   # NaN/Inf candidate never wins
    isfinite(fb) || return cand   # any finite candidate beats a non-finite incumbent
    # A valid minimum (usable covariance, EDM below goal) is always preferred
    # over an invalid one, whatever their fvals: an invalid pass with a lower
    # fval has no trustworthy curvature and is not a usable fit result.
    vc = is_valid(cand)
    vb = is_valid(best)
    vc != vb && return vc ? cand : best
    fc < fb && return cand
    return best
end

# Fixed-point (cycle) detection: true when `bfm`'s converged (x, fval)
# matches any previously-visited (x, fval) within the relative tolerances
# above — i.e. the retry map has returned to an already-explored minimum.
# fval is the coarse gate; position disambiguates fval-degenerate distinct
# minima. The per-coordinate length scale is max(|value|, |user step|).
# We deliberately do NOT include the converged `ext_errors`: on an invalid
# fit the int→ext Jacobian (near a bound or with a near-singular Hessian)
# can BLOW UP that uncertainty, which would widen the match window and risk
# merging two genuinely distinct minima — a false stop returning the worse
# fit. |value| and the (stable, pass-invariant) user step are sufficient
# scales. Erring tight only ever misses a cycle (≡ a few extra passes,
# harmless), never causes a false merge.
function _retry_is_fixed_point(bfm::BoundedFunctionMinimum,
                                visited::Vector{Tuple{Vector{Float64},Float64}},
                                base_errs::Vector{Float64})
    x = bfm.ext_values
    f = fval(bfm)
    isfinite(f) || return false   # NaN/Inf pass is not a usable fixed point
    @inbounds for (xj, fj) in visited
        isfinite(fj) || continue  # never match against a non-finite history entry
        abs(f - fj) <= max(_RETRY_FTOL_ABS, _RETRY_FTOL_REL * abs(fj)) || continue
        same = true
        for i in eachindex(x)
            scale = max(abs(x[i]), abs(xj[i]), abs(base_errs[i]), _RETRY_FTOL_ABS)
            if abs(x[i] - xj[i]) > _RETRY_XTOL_REL * scale
                same = false
                break
            end
        end
        same && return true
    end
    return false
end

# Build a fresh `Parameters` with values carried forward from a given
# `BoundedFunctionMinimum`. The user-original m.params is NOT mutated.
# Error semantics are mode-dependent:
# - `floor_errors = true` (default; migrad! pass-1 resume, retry loop,
#   use_simplex probe): errors = `max(bfm.ext_errors[i], p_old.error)`
#   — the post-MIGRAD ext_error is usually a tighter estimate, but near
#   a sin/sqrt bound the C++ Int2extError formula can collapse to a
#   value far smaller than the natural scale, which would seed the next
#   MIGRAD with steps below the numerical-gradient threshold. The `max`
#   floor with the original step protects against this regression
#   (review BLOCKING #1).
# - `floor_errors = false` (repeat `simplex(m)` resume): carry positive
#   finite fit errors AS-IS — iminuit's repeat m.simplex() seeds from
#   the current state errors even when they SHRANK below the
#   constructor steps (round-3 review counterexample: error=1.0 bowl
#   needs the un-floored 0.25 to reproduce iminuit's [0.5, 0.5]).
#   Degenerate fit errors (0/negative/non-finite) fall back to the
#   prior step.
# The two-arg form is used by the migrad! retry loop to build the seed
# for each successive pass without first stowing the intermediate BFM
# in `m.fmin`. The one-arg form is the implicit-resume entrypoint used
# at the top of `migrad!` and in `simplex(m::Minuit)`.
function _build_resume_params(m::Minuit, bfm::BoundedFunctionMinimum;
                               floor_errors::Bool = true)
    # Raw config: the config step is the user's ORIGINAL step (the
    # `floor_errors` floor), which must not pick up the fit-overlaid Hesse
    # error. Function barrier (issue #45): `m.params` and `m.fmin` are
    # abstractly-typed fields, so the loop lives in `_resume_params`, which
    # specializes on the concrete `Parameters` and result-vector types and
    # reads the canonical metadata/errors stores directly.
    return _resume_params(_init_params(m), bfm.ext_values, bfm.ext_errors,
                          floor_errors)
end

function _resume_params(cfg::Parameters, fit_values::AbstractVector{Float64},
                        fit_errors::AbstractVector{Float64},
                        floor_errors::Bool)
    md = getfield(cfg, :metadata)
    cfg_errs = getfield(cfg, :errors)
    n = length(md)
    new_pars = Vector{MinuitParameter}(undef, n)
    @inbounds for i in 1:n
        p_old = md[i]
        old_err = cfg_errs[i]
        e_fit = fit_errors[i]
        # `floor_errors = true` (migrad! retry loop): never resume with a
        # step smaller than the user's original — the historical retry
        # heuristic. `floor_errors = false` (repeat `simplex(m)`): carry
        # the fit error AS-IS like iminuit, whose repeat m.simplex()
        # seeds from the current state errors even when they SHRANK
        # below the constructor steps (verified 2.31.3: error=1.0 warm
        # bowl → 1st run errors [1.0, 0.25], 2nd run must seed 0.25 not
        # 1.0 to land on iminuit's [0.5, 0.5]). Degenerate fit errors
        # (0/negative/non-finite, e.g. after an all-NaN run) fall back
        # to the prior step so the resume stays usable.
        new_err = if floor_errors
            max(e_fit, old_err)
        else
            (isfinite(e_fit) && e_fit > 0) ? e_fit : old_err
        end
        new_pars[i] = MinuitParameter(p_old.name,
                                       fit_values[i],
                                       new_err;
                                       lower = p_old.lower,
                                       upper = p_old.upper,
                                       fixed = p_old.fixed)
    end
    return Parameters(new_pars, cfg)
end

_build_resume_params(m::Minuit; kwargs...) = _build_resume_params(m, m.fmin; kwargs...)

"""
    minos!(m::Minuit, par; strategy=m.strategy, tol=m.tol, maxcall=0,
           sigma=1, kwargs...) -> Minuit

Run MINOS for parameter `par` (integer index or String name). Updates
`m.minos_errors`. Requires `m.fmin` to be available (call `migrad!`
first). Returns `m`.

The crossing search is the C++ `MnFunctionCross` algorithm (parabolic
root-find, crossing tolerance `0.01·up` on the function value and `0.01`
on the step multiplier, the reported end point being the model prediction
at convergence, including Minuit2's early exit on the quadratic model when
the first probe already lies within the tolerance). The termination is
the same as Minuit2's, so the end points agree with it; on the smooth
fits of `test/test_minos_crossing_parity.jl` they satisfy `FCN_profile −
FCN_min = up` to about `1e-4·up`, while a strongly non-quadratic profile
can leave a larger deviation within the `0.01·up` tolerance, in Minuit2 as
here.

`strategy` defaults to the stored `m.strategy` (iminuit's `MnMinos(fcn,
fmin, self.strategy)`); as in Minuit2 the inner MIGRADs run one level
lower (`max(0, strategy − 1)`), and `tol` (iminuit's `m.tol`) is their
tolerance (`0.5·tol`). `maxcall` is the call budget of each inner MIGRAD
of the search, as in Minuit2; `maxcall=0` uses its default
`2(n+1)(200 + 100n + 5n²)`. The FCN calls spent are added to `m.nfcn`
(iminuit accumulates MIGRAD + HESSE + MINOS calls) and are also available
per parameter as `m.minos_errors[i].nfcn`.
"""
function minos!(m::Minuit, par::Integer;
                threaded_gradient::Union{Bool,Symbol} = m.threaded_gradient,
                print_level::Integer = m.print_level,
                kwargs...)
    1 <= par <= n_pars(_init_params(m)) ||
        throw(ArgumentError("par index $par out of bounds"))
    # Fixed parameters carry no MINOS error — skip silently and return `m`
    # so `minos!(m)` (all-params) and method chaining keep working.
    is_fixed(_init_params(m), Int(par)) && return m
    m.minos_errors[Int(par)] = _minos_error(m, Int(par);
                                              threaded_gradient = threaded_gradient,
                                              print_level = print_level, kwargs...)
    return m
end

# C++/iminuit default per-cross-search MINOS FCN budget (MnMinos.cxx
# :111-114): when the user passes maxcalls == 0,
#     maxcalls = 2·(nvar+1)·(200 + 100·nvar + 5·nvar²)
# where `nvar` is the number of variable (free) parameters
# (`MnUserParameterState::VariableParameters()`, the NativeMinuit `n_free`).
# Replaces the legacy hardcoded 1000, which could trip `fcn_limit` on
# larger fits where C++/iminuit would keep iterating. Each ± cross-search
# gets the full budget (C++ recomputes it per `FindCrossValue` call).
_minos_default_maxcalls(nvar::Integer) =
    2 * (nvar + 1) * (200 + 100 * nvar + 5 * nvar * nvar)

function _check_fit_errordef(m::Minuit)
    m.fmin.internal.up == m.fcn.up ||
        throw(ArgumentError("Call `migrad!(m)` after changing `errordef`"))
    return nothing
end

# Internal: compute the asymmetric MinosError for ONE parameter WITHOUT
# storing it on `m`. Shared choke point for `minos!` (which stores the
# result), `minos_lower`, and `minos_upper`. Validates, translates the
# iminuit / C++ MnMinos control-name kwargs to the internal
# `function_cross` names, and dispatches to the bounded / unbounded path.
function _minos_error(m::Minuit, par::Int;
                       threaded_gradient::Union{Bool,Symbol} = m.threaded_gradient,
                       print_level::Integer = m.print_level,
                       maxcall::Integer = 0,
                       tol::Union{Real,Nothing} = nothing,
                       toler::Union{Real,Nothing} = nothing,
                       kwargs...)
    m.fmin === nothing &&
        throw(ArgumentError("Call `migrad!(m)` before MINOS"))
    _check_fit_errordef(m)
    # Resolve the 3-way threaded_gradient policy (`:auto` → memoized probe).
    _tg = _use_threads(m, threaded_gradient)
    # MINOS derives sigma_i = sqrt(2·up·V[i,i]) from the inverse Hessian, so
    # it requires an actual covariance — not the identity placeholder that
    # simplex / scan leave behind. Force the user to call hesse(m) first
    # (review IMPORTANT #2 round-2).
    NativeMinuit.is_available(m.fmin.internal.state.error) ||
        throw(ArgumentError(
            "MINOS requires a covariance matrix. The last fit produced " *
            "no inverse Hessian (likely simplex/scan, or HESSE didn't " *
            "run). Call `hesse(m)` first."))
    1 <= par <= n_pars(_init_params(m)) ||
        throw(ArgumentError("par index $par out of bounds"))
    is_fixed(_init_params(m), par) &&
        throw(ArgumentError("MINOS is undefined for fixed parameter $par"))

    # iminuit / C++ MnMinos control-name translation. `maxcall` (iminuit,
    # singular) → internal `maxcalls`; `toler` (C++ MnMinos positional) and
    # `tol` (iminuit kwarg) both → internal `tlr`. When the user passes no
    # explicit `maxcall` (the `maxcall == 0` sentinel) we forward the C++/
    # iminuit n-scaled default budget (MnMinos.cxx:111-114) instead of
    # letting the downstream fall back to its legacy hardcoded 1000.
    # Explicit internal-name kwargs (`maxcalls` / `tlr`) passed by power
    # users still win over the translation via the final merge.
    fwd = NamedTuple()
    if maxcall > 0
        fwd = merge(fwd, (; maxcalls = Int(maxcall)))
    else
        fwd = merge(fwd, (; maxcalls = _minos_default_maxcalls(n_free(_init_params(m)))))
    end
    if toler !== nothing
        fwd = merge(fwd, (; tlr = Float64(toler)))
    elseif tol !== nothing
        fwd = merge(fwd, (; tlr = Float64(tol)))
    else
        fwd = merge(fwd, (; tlr = Float64(m.tol)))
    end
    # iminuit parity: `MnMinos(self._fcn, fm, self.strategy)` — the stored
    # strategy drives MINOS (inner MIGRADs at one level lower, as in C++
    # MnFunctionCross.cxx:106) unless the call overrides it.
    fwd = merge(fwd, (; strategy = m.strategy))
    fwd = merge(fwd, (; kwargs...))

    has_any_bound = has_limits(_init_params(m).metadata[par])
    me = _minos_error_dispatch(m, par, has_any_bound, _tg, print_level, fwd)
    # Account the calls on `m.nfcn` (iminuit: `self._fcn._nfcn` accumulates).
    getfield(m, :_extra_nfcn)[] += me.nfcn
    return me
end

function _minos_error_dispatch(m::Minuit, par::Int, has_any_bound::Bool,
                               _tg::Bool, print_level::Integer, fwd)
    if has_any_bound
        # Bound-aware EXT-coord MINOS (mirrors C++ MnMinos.cxx:119-131
        # architecture). Search runs in EXTERNAL coordinates with the
        # 1σ step truncated against the parameter bound BEFORE the
        # alpha-search starts. Inner MIGRAD at each probe uses the
        # bounded API, respecting bounds on the other free params.
        # Sign convention is automatic: no Jacobian-swap or sign-cross
        # detection needed; what comes out is directly the EXT error.
        #
        # Phase F: prefer `m.cfwg` (analytical gradient) when the user
        # supplied `grad=...` at construction — the inner MIGRAD chain
        # then runs through the AD path. Falls back to numerical `m.fcn`
        # when no gradient was supplied. (Codex review identified that
        # this path historically used `m.fcn` unconditionally, silently
        # dropping the AD gradient for bounded MINOS.)
        ext_cf = m.cfwg === nothing ? m.fcn : m.cfwg
        return _minos_external_via_function_cross(
            m.fmin, ext_cf, par;
            threaded_gradient = _tg,
            print_level = print_level, fwd...)
    else
        # Unbounded scanned parameter — search in the INTERNAL frame
        # (m.fmin.internal_cf takes internal coords; m.params.int_of_ext[par]
        # is the internal index of `par`).
        #
        # Mixed case (scanned param unbounded, some OTHER free params
        # bounded): the MnMinos linear-correlation pre-shift inside
        # `minos()` operates in internal coords. For bounded "other"
        # params it must additionally Int2ext + EXT clamp + Ext2int so
        # the pre-shifted internal value stays inside the valid
        # transform range (±π/2 for doubly-bounded). MINOS only needs
        # the configured bounds and index maps for this calculation.
        cfg = _init_params(m)
        me = minos(m.fmin.internal, m.fmin.internal_cf,
                   cfg.int_of_ext[par];
                   pars = cfg,
                   threaded_gradient = _tg,
                   print_level = print_level, fwd...)
        # The low-level result is INTERNAL-frame: `par_idx` is the free-
        # parameter index and the crossing snapshots are reduced free-length
        # vectors, so with a fixed parameter in the fit the published error
        # would name the wrong parameter and carry a truncated state.
        # `_externalize_minos` remaps the index through `ext_of_int`, expands
        # the snapshots to full external vectors, and is a bit-exact identity
        # on the published values (the scanned parameter is unbounded here).
        # Uses the raw config — mappings/bounds match `m.params`, and any
        # parameter mutation drops `m.fmin`, so its fixed values are the
        # fit's own.
        return _externalize_minos(me, _init_params(m))
    end
end

# Helper: run upper + lower function_cross_external and assemble a
# MinosError directly in EXT coords. The C++ analog is MnMinos.cxx's
# pair of MnFunctionCross calls (one per direction) wrapped in a
# MinosError constructor.
function _minos_external_via_function_cross(
    bfm,          # ::BoundedFunctionMinimum
    cf::AbstractCostFunction,
    par_idx::Int;
    tlr::Real = 0.1,
    maxcalls::Integer = 1000,
    strategy::Strategy = Strategy(1),
    prec::MachinePrecision = MachinePrecision(),
    threaded_gradient::Bool = false,
    sigma::Real = 1.0,
    print_level::Integer = 0,
)
    sigma > 0 ||
        throw(ArgumentError("sigma must be positive, got $sigma"))
    par = bfm.params.pars[par_idx]
    ext_min = bfm.ext_values[par_idx]
    ext_err = bfm.ext_errors[par_idx]
    # Compute the (truncated) ext step magnitudes for both directions.
    # For upper-search: step_up = min(par.upper, ext_min + ext_err) - ext_min
    #                          ≥ 0  (or 0 if saturated).
    # For lower-search: step_lo = max(par.lower, ext_min - ext_err) - ext_min
    #                          ≤ 0  (or 0 if saturated).
    # Use side-specific predicates only — has_limits would falsely
    # trigger on one-sided bounds (par.lower or par.upper = NaN → NaN
    # arithmetic). See function_cross_external for the same fix.
    step_up = ext_err
    if has_upper_limit(par)
        step_up = min(ext_err, par.upper - ext_min)
    end
    step_up = max(step_up, 0.0)
    step_lo = ext_err
    if has_lower_limit(par)
        step_lo = min(ext_err, ext_min - par.lower)
    end
    step_lo = max(step_lo, 0.0)

    # ── MnMinos linear-correlation pre-shift in EXT coords (C++
    # MnMinos.cxx:136-165). The bounded path operates in external
    # coords, so we compute the shift in INTERNAL (using the internal
    # inv_hessian), then Int2ext + EXT clamp per "other" free param,
    # producing a full length-n_total seed vector to hand to
    # `function_cross_external`. Mirrors C++ exactly:
    #     internal: xdev = xunit · m[ind,i]; xnew = xt[i] + dir · xdev
    #     ext:      unew = Int2ext(i, xnew); clamp; SetValue
    # Fixed parameters keep their converged ext value (the inner MIGRAD
    # never touches them).
    int_state = bfm.internal.state
    V_int = int_state.error.inv_hessian
    n_total = n_pars(bfm.params)
    n_free_int = n_free(bfm.params)
    ind_int = bfm.params.int_of_ext[par_idx]      # internal index of scanned
    seed_up_ext = nothing
    seed_lo_ext = nothing
    if 1 <= ind_int <= n_free_int && isfinite(V_int[ind_int, ind_int]) &&
            V_int[ind_int, ind_int] > 0
        sigma_int_ind = sqrt(max(2.0 * cf.up * V_int[ind_int, ind_int],
                                  prec.eps2))
        seed_up_ext = Vector{Float64}(undef, n_total)
        seed_lo_ext = Vector{Float64}(undef, n_total)
        # Sin-transform saturation limits for BothBounds pre-clamp
        # (review v2 IMPORTANT B). See src/minos.jl for the rationale —
        # same aliasing pathology applies to the bounded path.
        piby2 = 2.0 * atan(1.0)
        distnn_int = 8.0 * sqrt(prec.eps2)
        vlimhi_int = piby2 - distnn_int
        vlimlo_int = -piby2 + distnn_int
        @inbounds for ext_i in 1:n_total
            p_i = bfm.params.pars[ext_i]
            if is_fixed(p_i) || ext_i == par_idx
                seed_up_ext[ext_i] = bfm.ext_values[ext_i]
                seed_lo_ext[ext_i] = bfm.ext_values[ext_i]
                continue
            end
            i_int = bfm.params.int_of_ext[ext_i]
            # σ on the displacement, not on the HESSE step — see src/minos.jl.
            shift_int = Float64(sigma) * sigma_int_ind * (V_int[ind_int, i_int] /
                                          V_int[ind_int, ind_int])
            kind = bound_kind(p_i)
            xt_i_int = int_state.parameters.x[i_int]
            xnew_up_int = xt_i_int + shift_int        # dir = +1
            xnew_lo_int = xt_i_int - shift_int        # dir = -1
            # Pre-clamp INT for BothBounds before Int2ext to avoid
            # sin() aliasing on large linear pre-shifts.
            if kind == BothBounds
                xnew_up_int = clamp(xnew_up_int, vlimlo_int, vlimhi_int)
                xnew_lo_int = clamp(xnew_lo_int, vlimlo_int, vlimhi_int)
            end
            unew_up = int2ext(kind, xnew_up_int, p_i.lower, p_i.upper)
            unew_lo = int2ext(kind, xnew_lo_int, p_i.lower, p_i.upper)
            if has_upper_limit(p_i)
                unew_up = min(unew_up, p_i.upper)
                unew_lo = min(unew_lo, p_i.upper)
            end
            if has_lower_limit(p_i)
                unew_up = max(unew_up, p_i.lower)
                unew_lo = max(unew_lo, p_i.lower)
            end
            seed_up_ext[ext_i] = unew_up
            seed_lo_ext[ext_i] = unew_lo
        end
    end

    # gap M1: outer-guarded to avoid the @sprintf String alloc at level 0
    # (this helper is called per bounded-MINOS parameter request).
    if print_level >= 1
        _trace_info(print_level, "MnMinos",
                    @sprintf("Determination of upper error for par=%d (value=%.10g)",
                              par_idx, ext_min))
    end
    cr_up = function_cross_external(bfm, cf, par_idx, +1.0;
                                     tlr = tlr, maxcalls = maxcalls,
                                     strategy = strategy, prec = prec,
                                     threaded_gradient = threaded_gradient,
                                     sigma = sigma,
                                     print_level = print_level,
                                     other_param_seed_ext = seed_up_ext)
    if print_level >= 1
        _trace_info(print_level, "MnMinos",
                    @sprintf("Determination of lower error for par=%d (value=%.10g)",
                              par_idx, ext_min))
    end
    cr_lo = function_cross_external(bfm, cf, par_idx, -1.0;
                                     tlr = tlr, maxcalls = maxcalls,
                                     strategy = strategy, prec = prec,
                                     threaded_gradient = threaded_gradient,
                                     sigma = sigma,
                                     print_level = print_level,
                                     other_param_seed_ext = seed_lo_ext)

    # External errors. Cases per side:
    #   - search succeeded (valid)    → aopt · step (the asymmetric error)
    #   - search hit a bound (par_limit) → publish `bound − ext_min` (the
    #       physical distance from minimum to the constraining bound).
    #       Matches C++ MinosError::Upper() and iminuit's `m.merrors[].upper`
    #       semantics: "the parameter can move at most this much in this
    #       direction before hitting the bound."
    #   - other failure (fcn_limit, algorithmic invalid, etc.) → ±ext_err
    #       (the HESSE 1σ symmetric placeholder), mirroring C++
    #       MinosError::Upper/Lower (MinosError.h:54) which return
    #       `±State().Error(Parameter())` when invalid. Consistent with
    #       the unbounded MINOS path (src/minos.jl). Consumers MUST gate
    #       on `e.upper_valid`/`e.lower_valid` to distinguish real
    #       crossings from placeholders.
    # Sign convention: upper_err ≥ 0 by construction; lower_err ≤ 0.
    upper_err = if cr_up.valid
        cr_up.aopt * step_up
    elseif cr_up.par_limit
        par.upper - ext_min            # bound_distance (positive)
    else
        ext_err                        # ±σ_HESSE placeholder
    end
    lower_err = if cr_lo.valid
        -cr_lo.aopt * step_lo
    elseif cr_lo.par_limit
        par.lower - ext_min            # bound_distance (negative)
    else
        -ext_err                       # ±σ_HESSE placeholder
    end

    # M4: full ext-coord snapshot at the ±σ crossing. The bounded path
    # gets these from `MnCross.ext_state` (populated by
    # `function_cross_external`'s probe-Ref capture). `nothing` when no
    # valid inner BFM was ever reached on that side. The at-bound
    # `par_limit` case captures the snapshot from the last
    # truncated-but-valid probe — physically the "state at the bound".
    upper_state = cr_up.ext_state
    lower_state = cr_lo.ext_state

    # `upper_valid`/`lower_valid` lifted: clean crossing OR at-limit
    # both count as "MINOS analysis completed". Matches iminuit's
    # m.merrors[name].is_valid semantics (saturating against a bound is
    # a legitimate termination — the published bound_distance is a
    # physically meaningful value, not a failure indicator). The
    # MnCross-level `valid` stays C++-faithful (false at par_limit);
    # we lift the semantics only at the user-facing MinosError layer.
    # par_limit and fcn_limit remain PER-SIDE and DISTINGUISHABLE
    # (round-3 I-4): par_limit = "hit a bound", fcn_limit = "budget".
    return MinosError(par_idx, ext_min,
                       upper_err, lower_err,
                       cr_up.valid || cr_up.par_limit,
                       cr_lo.valid || cr_lo.par_limit,
                       cr_up.new_min, cr_lo.new_min,
                       cr_up.fcn_limit, cr_lo.fcn_limit,
                       cr_up.par_limit, cr_lo.par_limit,
                       cr_up.nfcn + cr_lo.nfcn,
                       upper_state, lower_state)
end
function minos!(m::Minuit, par_name::AbstractString; kwargs...)
    par_idx = ext_index(_init_params(m), String(par_name))
    return minos!(m, par_idx; kwargs...)
end

"""
    minos!(m::Minuit; kwargs...) -> Minuit

Run MINOS on all free parameters.
"""
function minos!(m::Minuit; kwargs...)
    for ext_idx in 1:n_pars(_init_params(m))
        is_fixed(_init_params(m), ext_idx) && continue
        minos!(m, ext_idx; kwargs...)
    end
    return m
end

"""
    minos_upper(m::Minuit, par; kwargs...) -> Float64
    minos_lower(m::Minuit, par; kwargs...) -> Float64

Return ONLY the upper (`minos_upper`, ≥ 0) or lower (`minos_lower`, ≤ 0)
asymmetric MINOS error for parameter `par` (Integer index or String name).
Mirror of C++ `MnMinos::Upper` / `MnMinos::Lower`
(`reference/Minuit2_cpp/inc/Minuit2/MnMinos.h:50-58`).

The sign convention matches [`MinosError`](@ref)`.upper` / `.lower`:
`minos_upper` is one σ to the right (positive), `minos_lower` one σ to the
left (negative). The returned value is identical to the corresponding side
of a full [`minos!`](@ref)`(m, par)` (same `function_cross` machinery).

Unlike `minos!`, these are **queries**: they do NOT store anything in
`m.minos_errors`, matching the C++ const accessors. The full asymmetric
error is computed internally and the requested side returned — if you
need both sides, prefer a single `minos!(m, par)`. The FCN calls they
make are still added to `m.nfcn`, which counts every evaluation spent on
the current fit result.

Accepts the same control kwargs as `minos!`: `maxcall`, `tol` / `toler`,
`sigma`, `strategy` (default `m.strategy`), `print_level`.
"""
function minos_upper(m::Minuit, par::Integer; kwargs...)
    return _minos_error(m, Int(par); kwargs...).upper
end
minos_upper(m::Minuit, par::AbstractString; kwargs...) =
    minos_upper(m, ext_index(_init_params(m), String(par)); kwargs...)
minos_upper(m::Minuit, par::Symbol; kwargs...) =
    minos_upper(m, String(par); kwargs...)

"""
    minos_lower(m::Minuit, par; kwargs...) -> Float64

The lower (≤ 0) side of the asymmetric MINOS error for parameter `par`
(Integer index or String name). It does not store a MINOS result in `m`, but
its objective evaluations increase `m.nfcn`. The returned scalar has no
crossing/limit flags; use the stored [`MinosError`](@ref) from `minos!`
for uncertainty reporting.
See [`minos_upper`](@ref) for the full description, sign convention, and the
shared control keyword arguments (`maxcall`, `tol`/`toler`, `sigma`, `strategy`,
`print_level`).
"""
function minos_lower(m::Minuit, par::Integer; kwargs...)
    return _minos_error(m, Int(par); kwargs...).lower
end
minos_lower(m::Minuit, par::AbstractString; kwargs...) =
    minos_lower(m, ext_index(_init_params(m), String(par)); kwargs...)
minos_lower(m::Minuit, par::Symbol; kwargs...) =
    minos_lower(m, String(par); kwargs...)

"""
    contour_ellipse(m::Minuit, par_x, par_y; npoints=20, bins=nothing, kwargs...) -> ContoursError

Compute a fast approximate 2D contour — a (possibly asymmetric) **error
ellipse** built from the two axes' MINOS errors + the off-diagonal
covariance. `par_x` / `par_y` may be Integer or String. The `bins=...`
kwarg is an IMinuit.jl-compatible alias for `npoints` (takes precedence
when both are passed).

Cheap (2 MINOS runs, no boundary search) but assumes the FCN is
near-quadratic. For the exact MnContours boundary use [`mncontour`](@ref);
for an iminuit-style FCN landscape grid use [`contour_grid`](@ref).
(Named `contour` before 0.5.0.)
"""
function contour_ellipse(m::Minuit, par_x::Integer, par_y::Integer;
                  npoints::Integer = 20,
                  bins::Union{Integer,Nothing} = nothing,
                  threaded_gradient::Union{Bool,Symbol} = m.threaded_gradient,
                  kwargs...)
    m.fmin === nothing &&
        throw(ArgumentError("Call `migrad!(m)` before `contour_ellipse(m, ...)`"))
    _check_fit_errordef(m)
    _tg = _use_threads(m, threaded_gradient)
    npts = bins === nothing ? Int(npoints) : Int(bins)
    cfg = _init_params(m)
    ix = cfg.int_of_ext[par_x]
    iy = cfg.int_of_ext[par_y]
    # Use the internal-coord-wrapped CostFunction (parallel-review #4
    # A7/B4 — see minos! for the rationale).
    ce = contour_ellipse(m.fmin.internal, m.fmin.internal_cf, ix, iy;
                  npoints = npts,
                  threaded_gradient = _tg, kwargs...)
    # The contour runs in internal coords; return physical (external) ones,
    # matching `m.values` (no-op for unbounded params). See
    # `_externalize_contour`.
    return _externalize_contour(ce, m.params, par_x, par_y)
end

function contour_ellipse(m::Minuit, px::AbstractString, py::AbstractString;
                  kwargs...)
    return contour_ellipse(m, ext_index(_init_params(m), String(px)),
                      ext_index(_init_params(m), String(py)); kwargs...)
end

# 0.5.0 rename (rationale at the low-level deprecation in src/contours.jl).
# `false` = export_old off: re-exporting `contour` would re-introduce the
# `Plots.contour` ambiguity the rename exists to fix. Qualified
# `NativeMinuit.contour(...)` keeps working, with a deprecation warning.
Base.@deprecate contour(m::Minuit, par_x::Integer, par_y::Integer; kwargs...) contour_ellipse(m, par_x, par_y; kwargs...) false
Base.@deprecate contour(m::Minuit, px::AbstractString, py::AbstractString; kwargs...) contour_ellipse(m, px, py; kwargs...) false

# ─────────────────────────────────────────────────────────────────────────────
# Property-style access (iminuit copy-paste compatibility)
# ─────────────────────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────────────────────
# Write-back parameter views (iminuit `ValueView` / `LimitView` parity).
#
# `m.values`, `m.errors`, `m.fixed`, and `m.limits` each return a
# lightweight `ParameterView` that READS live from `m` and WRITES back
# through the per-parameter mutators. This makes iminuit's canonical
# indexed-assignment idiom mutate `m` in place instead of a throwaway
# copy (the silent-no-op bug this type fixes):
#
#     m.fixed["alpha"] = true            # → fix!(m, "alpha")
#     m.values["x"]    = 1.5             # → set_value!(m, "x", 1.5)
#     m.errors[1]      = 0.3             # → set_error!(m, 1, 0.3)
#     m.limits["x"]    = (0.0, nothing)  # → set_limits!(m, "x", 0.0, nothing)
#     m.limits["x"]    = nothing         # → remove_limits!(m, "x")
#
# Each view subtypes `AbstractVector{T}` so *reading* is byte-for-byte
# what these properties used to return as freshly built `Vector`s: `==`
# against a plain `Vector`, `collect`, `copy`, broadcasting
# (`m.values .+ 1`), iteration, and scalar `getindex` all work
# unchanged (the AbstractArray fallbacks derive them from `size` +
# `getindex`, and `similar`/`copy` produce a plain `Array`). The `kind`
# type parameter (`:values`/`:errors`/`:fixed`/`:limits`) selects the
# read source and write target; `T` is the element type.
#
# Indexing accepts an `Int` (1-based external index) OR an
# `AbstractString` (parameter name → `ext_index`). Writes route through
# the same mutators as the explicit API, so cache-invalidation
# (`m.fmin=nothing`, `empty!(m.minos_errors)`) and validation are
# guaranteed identical. Whole-vector assignment (`m.values = [...]`) is
# handled by `setproperty!` and is unaffected.
# ─────────────────────────────────────────────────────────────────────────────

struct ParameterView{kind,T} <: AbstractVector{T}
    m::Minuit
end

# `:limits` reads/writes `(lower, upper)` tuples (NaN sentinel = absent
# bound), matching the pre-view `[(p.lower, p.upper) for p in ...]`.
_view_eltype(::Val{:values}) = Float64
_view_eltype(::Val{:errors}) = Float64
_view_eltype(::Val{:fixed})  = Bool
_view_eltype(::Val{:limits}) = Tuple{Float64,Float64}

ParameterView(m::Minuit, kind::Symbol) =
    ParameterView{kind,_view_eltype(Val(kind))}(m)

# All views span every (free AND fixed) parameter, like iminuit. Read the raw
# config field directly: the view's count/structure is fit-independent, and
# routing through the fit-overlaid `m.params` property would rebuild a
# `Parameters` on every `size`/index call.
Base.size(v::ParameterView) = (n_pars(_init_params(v.m)),)
Base.IndexStyle(::Type{<:ParameterView}) = IndexLinear()

# `copy(m.values)` / `copy(m.errors)` must reproduce the user's COORDINATE
# CONTAINER, not a bare `Array`. Several helpers (`mnprofile`, `contour_grid`,
# the `threaded_gradient=:auto` probe) re-seed a fit or evaluate the raw
# objective from such a copy; with the AbstractArray fallback they handed a
# plain `Vector` to a function written against named components.
#
# Only same-length Float64 requests are redirected: an off-size or
# foreign-eltype `similar` has no meaningful mapping onto the parameter axes,
# so it falls back to a dense vector. `:fixed`/`:limits` views never reach
# here — their element types are `Bool`/`Tuple`, not `Float64`.
function Base.similar(v::ParameterView{kind,Float64}, ::Type{T},
                      dims::Base.Dims{1}) where {kind,T}
    cfg = _init_params(v.m)
    (T === Float64 && dims == (n_pars(cfg),)) || return Vector{T}(undef, dims[1])
    return similar(cfg.values, Float64)
end

# ── reads (live; mirror the old getproperty branches exactly) ────────────────
# `:values`/`:errors` prefer the post-fit external vector when a fit is
# cached, else the stored initial value/step.
_view_get(::Val{:values}, m::Minuit, i::Int) =
    m.fmin === nothing ? getfield(_init_params(m), :values)[i] :
                         m.fmin.ext_values[i]
_view_get(::Val{:errors}, m::Minuit, i::Int) =
    m.fmin === nothing ? getfield(_init_params(m), :errors)[i] :
                         m.fmin.ext_errors[i]
_view_get(::Val{:fixed}, m::Minuit, i::Int) =
    getfield(_init_params(m), :metadata)[i].fixed
function _view_get(::Val{:limits}, m::Minuit, i::Int)
    md = getfield(_init_params(m), :metadata)[i]
    return (md.lower, md.upper)
end

@inline function Base.getindex(v::ParameterView{kind}, i::Int) where {kind}
    @boundscheck checkbounds(v, i)
    return _view_get(Val(kind), v.m, i)
end

# Name indexing: `m.values["x"]`. `ext_index` throws `KeyError` for an
# unknown name (same as the explicit mutators).
Base.getindex(v::ParameterView, name::AbstractString) =
    v[ext_index(_init_params(v.m), String(name))]

# ── writes (route through the per-parameter mutators) ────────────────────────
_view_set!(::Val{:values}, m::Minuit, i::Int, val) = set_value!(m, i, val)
_view_set!(::Val{:errors}, m::Minuit, i::Int, val) = set_error!(m, i, val)
_view_set!(::Val{:fixed}, m::Minuit, i::Int, val) =
    Bool(val) ? fix!(m, i) : release!(m, i)
# `m.limits[i] = (lo, hi)` (either side may be `nothing`/`±Inf` → absent)
# or `m.limits[i] = nothing` to clear both. Mirrors `_bulk_set_limits!`.
function _view_set!(::Val{:limits}, m::Minuit, i::Int, val)
    if val === nothing
        remove_limits!(m, i)
    elseif val isa Union{Tuple,AbstractVector} && length(val) == 2
        set_limits!(m, i, val[1], val[2])
    else
        # A scalar (e.g. `m.limits[i] = 5.0`) would otherwise throw a
        # cryptic destructuring `BoundsError`; give the user-facing API a
        # clear message instead.
        throw(ArgumentError(
            "m.limits[par] expects a 2-tuple `(lo, hi)` (either side may be " *
            "`nothing`/`±Inf`) or `nothing` to clear; got $(typeof(val))"))
    end
end

@inline function Base.setindex!(v::ParameterView{kind}, val, i::Int) where {kind}
    @boundscheck checkbounds(v, i)
    _view_set!(Val(kind), v.m, i, val)
    return v
end

Base.setindex!(v::ParameterView, val, name::AbstractString) =
    setindex!(v, val, ext_index(_init_params(v.m), String(name)))

# ─────────────────────────────────────────────────────────────────────────────
# Config vs. fit-overlaid parameters (issue #38)
#
# `Minuit` deliberately never mutates its stored `Parameters` field: it holds
# the constructor-time configuration — the initial values, the user's per-
# parameter step sizes, bounds, and fixed flags — and the fit result lives in
# `m.fmin`. The `m.values`/`m.errors` views already overlay the converged
# external vectors on top of that config. Before the fix for issue #38,
# `m.params.pars` exposed the RAW config, so `m.params.pars[i].value` still
# showed the *initial* value after `migrad!`, silently disagreeing with
# `m.values[i]`. iminuit's `m.params` reflects the fit, so NativeMinuit now does
# too: the PUBLIC `m.params` property returns a fit-overlaid copy when a fit is
# cached (see `getproperty`).
#
# Internal seed / retry / resume / cold-start code must still read the
# UNMODIFIED config (e.g. the retry length scale and `reset(m)` semantics depend
# on the original user step, not the post-fit Hesse error). Those call sites use
# `_init_params(m)` — the raw field — instead of the `m.params` property.
#
# One deliberate exception (issue #46): the user-facing MUTATORS (`fix!`,
# `set_value!`, `m.limits[i] = …`, the bulk setters, …) edit the CURRENT state,
# not the constructor state. When a fit is cached they first commit the fitted
# external VALUES into the stored config (via `_mutation_base_pars`) and then
# apply the edit — iminuit mutates its current `MnUserParameterState` the same
# way, so `m.fixed[i] = True` there keeps the fitted values and the next
# `migrad` continues from them. Only the values are committed; the user's step
# sizes stay, so the retry length scale and the resume floor keep their meaning.
# ─────────────────────────────────────────────────────────────────────────────

"`_init_params(m)` — the raw constructor-time `Parameters` (never fit-overlaid)."
_init_params(m::Minuit) = getfield(m, :params)

# Same structure as `cfg` (names, bounds, fixed flags, int↔ext maps, precision)
# but the canonical value/error vectors replaced by the converged external
# vectors from `bfm`. Guarantees `m.params.pars[i].value == m.values[i]` and
# `m.params.pars[i].error == m.errors[i]`. Every mutable container is copied
# (shallowly — the records are immutable), so the overlay shares NO mutable
# container with `cfg` or `m.fmin`: mutating anything reachable from the
# returned object never affects `m` (isolation invariant). This is cheaper
# than the old record rebuild: no per-parameter record construction, no
# duplicate-name check, no Dict re-insertion (`copy(::Dict)` duplicates the
# tables without re-hashing). `IE` is inherited from the config: any
# structure-changing mutation drops `m.fmin` first, so an overlay is only
# ever built for the config it belongs to. Type parameter bound from the
# actual allocation (`similar` need not return `typeof(cfg.values)`).
function _fit_overlaid_params(cfg::Parameters{<:Any,IE},
                              bfm::BoundedFunctionMinimum) where {IE}
    vals = similar(cfg.values, Float64); copyto!(vals, bfm.ext_values)
    errs = similar(cfg.values, Float64); copyto!(errs, bfm.ext_errors)
    return Parameters{typeof(vals),IE}(
        copy(cfg.metadata), copy(cfg.ext_of_int), copy(cfg.int_of_ext),
        copy(cfg.name_to_ext), cfg.prec, vals, errs)
end

function _has_current_covariance(m::Minuit, fit = m.fmin)
    return fit !== nothing && fit.internal.up == m.fcn.up && _has_covariance_estimate(fit)
end

function Base.getproperty(m::Minuit, name::Symbol)
    if name === :values
        return ParameterView(m, :values)
    elseif name === :params
        # iminuit parity (issue #38): reflect the fit when one is cached, so
        # `m.params.pars[i].value/.error` agree with `m.values`/`m.errors`.
        # Internal config consumers call `_init_params(m)` for the raw field.
        cfg = getfield(m, :params)
        fmin = getfield(m, :fmin)
        return fmin === nothing ? cfg : _fit_overlaid_params(cfg, fmin)
    elseif name === :errors
        return ParameterView(m, :errors)
    elseif name === :fval
        return m.fmin === nothing ? NaN : fval(m.fmin)
    elseif name === :edm
        return m.fmin === nothing ? NaN : edm(m.fmin)
    elseif name === :nfcn
        # Calls recorded on the published fit result (its MIGRAD pass and
        # HESSE) plus the calls of the current fit that are not on it (other
        # retry passes, Simplex passes, MINOS): iminuit's `nfcn` counts all.
        return m.fmin === nothing ? 0 :
               nfcn(m.fmin) + getfield(m, :_extra_nfcn)[]
    # iminuit/IMinuit.jl alias: `ncalls`
    elseif name === :ncalls
        return m.fmin === nothing ? 0 :
               nfcn(m.fmin) + getfield(m, :_extra_nfcn)[]
    elseif name === :valid
        return m.fmin === nothing ? false : is_valid(m.fmin)
    # iminuit/IMinuit.jl alias: `is_valid`
    elseif name === :is_valid
        return m.fmin === nothing ? false : is_valid(m.fmin)
    elseif name === :covariance
        return m.fmin === nothing ? nothing : ext_covariance(m.fmin)
    elseif name === :ndim
        # Count/names/maps are fit-independent — read the raw field so we don't
        # rebuild the fit-overlaid `m.params` just to size it.
        return n_pars(_init_params(m))
    elseif name === :npar
        return n_free(_init_params(m))
    # ── IMinuit.jl property aliases ───────────────────────────────
    elseif name === :parameters
        # iminuit's `parameters` is a tuple of parameter names
        return Tuple(p.name for p in _init_params(m).pars)
    elseif name === :fixed
        return ParameterView(m, :fixed)
    elseif name === :limits
        return ParameterView(m, :limits)
    elseif name === :errordef
        return m.fcn.up
    elseif name === :up
        return m.fcn.up
    elseif name === :merrors
        # iminuit's MINOS errors dict, keyed by parameter name
        out = Dict{String,MinosError}()
        for (i, e) in m.minos_errors
            out[_init_params(m).pars[i].name] = e
        end
        return out
    elseif name === :accurate
        # iminuit's `m.accurate` ≡ "covariance is reliable"
        fit = getfield(m, :fmin)
        return _has_current_covariance(m, fit) && _covariance_is_reliable(fit)
    elseif name === :matrix
        # IMinuit.jl-compatible: `m.matrix` returns the external
        # covariance matrix as a `Matrix{Float64}` (free-parameter
        # block, matching IMinuit.jl's `f.matrix` getproperty hook).
        # `nothing` if MIGRAD hasn't run or no covariance available.
        return matrix(m)
    elseif name === :nfit
        # iminuit-compatible: total degrees of free parameters
        return n_free(_init_params(m))
    elseif name === :ngrad
        # IMinuit.jl/iminuit-compatible: gradient call counter (only
        # nonzero when `grad=...` was supplied)
        return m.cfwg === nothing ? 0 : m.cfwg.ngrad[]
    else
        return getfield(m, name)
    end
end

function _replace_cost_function!(m::Minuit, cf::CostFunction)
    grad = m.cfwg
    cf_with_gradient = if grad !== nothing && grad.f === cf.f
        CostFunctionWithGradient(cf.f, grad.g, cf.up, cf.nfcn, grad.ngrad,
                                 cf.n_nonfinite; check_gradient = grad.check_gradient)
    else
        nothing
    end
    setfield!(m, :fcn, cf)
    setfield!(m, :cfwg, cf_with_gradient)
    return cf
end

# Settable iminuit-compatible properties. Lets users tune
# `m.strategy`, `m.tol`, `m.print_level`, `m.errordef`/`m.up`,
# `m.values`, `m.errors`, `m.limits`, `m.fixed` between fits without
# rebuilding the Minuit object.
function Base.setproperty!(m::Minuit, name::Symbol, val)
    if name === :fmin
        # A new fit owns its call count and MINOS results. Assign the result
        # first so a rejected assignment cannot invalidate the current fit.
        val !== nothing && val === getfield(m, :fmin) && return val
        setfield!(m, :fmin, val)
        getfield(m, :_extra_nfcn)[] = 0
        empty!(getfield(m, :minos_errors))
        return val
    elseif name === :strategy
        setfield!(m, :strategy, val isa Strategy ? val : Strategy(Int(val)))
    elseif name === :tol
        setfield!(m, :tol, Float64(val))
    elseif name === :print_level
        setfield!(m, :print_level, Int(val))
    elseif name === :ndata
        # Number of data points for the χ²/ndf + p-value display line.
        # Accept an integer count or `nothing` to clear it; coerce Reals
        # to Int so `m.ndata = length(data)` works regardless of eltype.
        setfield!(m, :ndata, val === nothing ? nothing : Int(val))
    elseif name === :errordef || name === :up
        new_up = Float64(val)
        new_up == m.fcn.up && return val
        _replace_cost_function!(m, CostFunction(m.fcn.f, new_up, m.fcn.nfcn, m.fcn.n_nonfinite))
        empty!(getfield(m, :minos_errors))
        return val
    elseif name === :fcn
        old = getfield(m, :fcn)
        val === old && return val
        _replace_cost_function!(m, val)
        old.f === val.f || setfield!(m, :ndata, nothing)
        getfield(m, :_auto_threads)[] = nothing
        m.fmin = nothing
        return val
    elseif name === :values
        # iminuit-style `m.values = [...]`: replaces the per-parameter
        # initial values. Routed through `set_value!` so the cache-
        # invalidation semantics are guaranteed identical to the
        # per-parameter mutator (review IMPORTANT round-3).
        _bulk_set_values!(m, val)
    elseif name === :errors
        _bulk_set_errors!(m, val)
    elseif name === :limits
        _bulk_set_limits!(m, val)
    elseif name === :fixed
        _bulk_set_fixed!(m, val)
    else
        setfield!(m, name, val)
    end
end

# ─────────────────────────────────────────────────────────────────────────────
# Per-parameter mutators (gap M3) — mirror C++ `MnUserParameters` methods.
#
# C++ refs:
#   reference/Minuit2_cpp/inc/Minuit2/MnUserParameters.h:75-95
#   reference/Minuit2_cpp/src/MnApplication.cxx:117-180
#
# Each mutator accepts an `Integer` (1-based external index) OR an
# `AbstractString` (parameter name → `ext_index` lookup), rebuilds the
# single touched `MinuitParameter` in place, then invalidates the
# cached fit (`m.fmin = nothing`, `empty!(m.minos_errors)`) — matching
# the same staleness rule the bulk `setproperty!` paths use. The bulk
# `m.values=...` / `m.errors=...` / `m.fixed=...` / `m.limits=...`
# setters route through these mutators so behavior cannot drift.
#
# All mutators edit the CURRENT state (issue #46): when a fit is cached, the
# fitted external values of every parameter are first committed into the
# stored config (`_mutation_base_pars`), so e.g. `fix!` after `migrad!`
# freezes the parameter at its FITTED value and the next fit continues from
# the fitted point — the iminuit behavior (its setters mutate the current
# `MnUserParameterState`). Step sizes are NOT committed; see
# `_mutation_base_pars` for why.
#
# Returns `m` for chaining: `m |> migrad! |> (m -> fix!(m,"alpha")) |> migrad!`.
# ─────────────────────────────────────────────────────────────────────────────

# Validate `i` is a usable external index; throw `BoundsError` otherwise.
# Rejects `Bool` explicitly — `Bool <: Integer` in Julia, so without this
# guard `fix!(m, true)` would dispatch into the Integer method and the
# error would only surface from `Base.checkbounds` one line later with
# a confusing "invalid index: true of type Bool" message.
@inline function _check_par_index(m::Minuit, i::Integer)
    i isa Bool &&
        throw(ArgumentError("parameter index must be an Integer, got Bool"))
    cfg = _init_params(m)
    1 <= i <= n_pars(cfg) ||
        throw(BoundsError(cfg.pars, i))
    return nothing
end

# Replace the entire `pars` vector, rebuild `Parameters` (so
# `ext_of_int` / `int_of_ext` / `name_to_ext` caches stay consistent),
# and drop any cached fit. Single atomic commit point — both
# per-parameter and bulk setters land here.
function _replace_all_params!(m::Minuit, new_pars::Vector{MinuitParameter})
    setfield!(m, :params, Parameters(new_pars, _init_params(m)))
    m.fmin = nothing
    return m
end

# Base parameter vector a mutator edits (issue #46). Without a cached fit it
# is a fresh copy of the raw config. With one, each parameter's VALUE is
# replaced by the fit's external value first — a mutation between fits edits
# the CURRENT state, so `fix!`/`release!`/`set_limits!`… preserve the fitted
# values of every parameter and the next `migrad!` continues from them
# (iminuit parity: its setters mutate the current `MnUserParameterState`).
# Only the values are committed. The step sizes (and bounds, names, fixed
# flags) stay at the stored config — deliberately unlike iminuit's state
# carry, which also carries the post-fit Hesse errors: the user's original
# step is the pass-invariant retry length scale and the `_build_resume_params`
# floor (review BLOCKING #1 — near a sin/sqrt bound the Int2extError formula
# can collapse far below the natural scale), and `set_error!` must keep
# meaning "the user's step". Committed values come from `fmin.ext_values`
# whether or not the fit validated — same rule as the `m.values` view.
function _mutation_base_pars(m::Minuit)
    # Function barrier (issue #45): `m.params`/`m.fmin` are abstractly-typed
    # fields; the record materialization specializes on the concrete
    # `Parameters` (and committed-values vector) inside `_mutation_records`.
    fmin = getfield(m, :fmin)
    return _mutation_records(_init_params(m),
                             fmin === nothing ? nothing : fmin.ext_values)
end

function _mutation_records(cfg::Parameters, committed_values)
    new_pars = collect(cfg.pars)
    committed_values === nothing && return new_pars
    @inbounds for i in eachindex(new_pars)
        p = new_pars[i]
        new_pars[i] = MinuitParameter(p.name, committed_values[i], p.error;
                                       lower = p.lower, upper = p.upper,
                                       fixed = p.fixed)
    end
    return new_pars
end

# Per-parameter pivot: clone the current state (fitted values committed, see
# `_mutation_base_pars`), rebuild entry `i` from its CURRENT parameter via
# `build`, commit. The builder receives the current par so e.g. `fix!` after
# `migrad!` freezes the parameter AT ITS FITTED VALUE, not the initial one.
function _replace_one_param!(build, m::Minuit, i::Int)
    new_pars = _mutation_base_pars(m)
    new_pars[i] = build(new_pars[i])
    return _replace_all_params!(m, new_pars)
end

# Normalize a user-supplied bound spec to the `MinuitParameter` storage
# convention (NaN = absent). `nothing` and `±Inf` both mean "no bound",
# matching the existing bulk-limits setter behavior.
_normalize_bound(::Nothing) = NaN
function _normalize_bound(x::Real)
    xf = Float64(x)
    return (isnan(xf) || isinf(xf)) ? NaN : xf
end

# ── Builder helpers (validate + construct, no commit) ────────────────────────
#
# Each `_build_*_par(p, ...)` returns a NEW `MinuitParameter` derived from
# `p` with the requested field updated. Validation throws here (NaN for
# value, negative/NaN for error, lo >= up for limits via the
# `MinuitParameter` ctor). Used by both per-parameter mutators (one
# build, one commit) and bulk setters (build N first, commit once, so
# any single-element failure leaves `m` unchanged — exception atomicity).
function _build_value_par(p::MinuitParameter, v::Real)
    vf = Float64(v)
    isfinite(vf) ||
        throw(ArgumentError("set_value!: value must be finite, got $v"))
    return MinuitParameter(p.name, vf, p.error;
                             lower = p.lower, upper = p.upper, fixed = p.fixed)
end

function _build_error_par(p::MinuitParameter, e::Real)
    ef = Float64(e)
    (isfinite(ef) && ef >= 0) ||
        throw(ArgumentError("set_error!: step must be finite and ≥ 0, got $e"))
    return MinuitParameter(p.name, p.value, ef;
                             lower = p.lower, upper = p.upper, fixed = p.fixed)
end

function _build_fixed_par(p::MinuitParameter, fix::Bool)
    return MinuitParameter(p.name, p.value, p.error;
                             lower = p.lower, upper = p.upper, fixed = fix)
end

function _build_limits_par(p::MinuitParameter, lo, up)
    return MinuitParameter(p.name, p.value, p.error;
                             lower = _normalize_bound(lo),
                             upper = _normalize_bound(up),
                             fixed = p.fixed)
end

"""
    fix!(m::Minuit, par::Union{Integer,AbstractString}) -> Minuit

Mark parameter `par` as fixed (excluded from optimization). Mirrors
C++ `MnUserParameters::Fix(i)` / `Fix(name)`. Drops `m.fmin` and
clears `m.minos_errors`. Returns `m` for chaining.

If a fit is cached, the CURRENT (fitted) values of all parameters are
kept — `par` is frozen at its fitted value, not reset to its initial
one, and the next `migrad!` continues from the fitted point (iminuit
parity, issue #46).

`par` is either the 1-based external index or the parameter name.
Already-fixed parameters are still re-fixed (no-op on the fixed flag,
but cache is still invalidated for consistency).

```julia
fix!(m, 1)
fix!(m, "alpha")
```
"""
fix!(m::Minuit, par::AbstractString) =
    fix!(m, ext_index(_init_params(m), String(par)))
function fix!(m::Minuit, i::Integer)
    _check_par_index(m, i)
    return _replace_one_param!(p -> _build_fixed_par(p, true), m, Int(i))
end

"""
    release!(m::Minuit, par::Union{Integer,AbstractString}) -> Minuit

Clear parameter `par`'s fixed flag (re-include in optimization).
Mirrors C++ `MnUserParameters::Release(i)` / `Release(name)`. Drops
`m.fmin` and clears `m.minos_errors`. Returns `m` for chaining.

If a fit is cached, the current (fitted) values of all parameters are
kept, so the released parameter re-enters the fit from where the last
fit left it (iminuit parity, issue #46).

Pairs with [`fix!`](@ref) for fix-fit-release-fit profile-likelihood
scans:

```julia
fix!(m, "alpha"); migrad!(m); release!(m, "alpha"); migrad!(m)
```
"""
release!(m::Minuit, par::AbstractString) =
    release!(m, ext_index(_init_params(m), String(par)))
function release!(m::Minuit, i::Integer)
    _check_par_index(m, i)
    return _replace_one_param!(p -> _build_fixed_par(p, false), m, Int(i))
end

"""
    set_value!(m::Minuit, par::Union{Integer,AbstractString}, v::Real) -> Minuit

Set parameter `par`'s current value to `v` (the starting value of the
next fit). Mirrors C++ `MnUserParameters::SetValue(i, v)` /
`SetValue(name, v)`. Drops `m.fmin` and clears `m.minos_errors`.
Returns `m` for chaining.

If a fit is cached, the OTHER parameters keep their fitted values
(iminuit parity, issue #46) — only `par` moves to `v`.

`v` must be finite (NaN / ±Inf throw `ArgumentError`) — matches the
iminuit Python wrapper's `setattr` guard. The int↔ext transform clamps
to bounds at minimization time, so no value-vs-limits check is done
here (matches C++).
"""
set_value!(m::Minuit, par::AbstractString, v::Real) =
    set_value!(m, ext_index(_init_params(m), String(par)), v)
function set_value!(m::Minuit, i::Integer, v::Real)
    _check_par_index(m, i)
    return _replace_one_param!(p -> _build_value_par(p, v), m, Int(i))
end

"""
    set_error!(m::Minuit, par::Union{Integer,AbstractString}, e::Real) -> Minuit

Set parameter `par`'s step size to `e`. Mirrors C++
`MnUserParameters::SetError(i, e)` / `SetError(name, e)`. Drops
`m.fmin` and clears `m.minos_errors`. Returns `m` for chaining.

`e` must be finite and non-negative (NaN / ±Inf / negative throw
`ArgumentError`). A non-positive step would degrade the numerical
gradient floor and could silently poison the seed.
"""
set_error!(m::Minuit, par::AbstractString, e::Real) =
    set_error!(m, ext_index(_init_params(m), String(par)), e)
function set_error!(m::Minuit, i::Integer, e::Real)
    _check_par_index(m, i)
    return _replace_one_param!(p -> _build_error_par(p, e), m, Int(i))
end

"""
    set_limits!(m::Minuit, par, lo, up) -> Minuit

Set parameter `par`'s bounds to `(lo, up)`. Mirrors C++
`MnUserParameters::SetLimits(i, lo, up)` / `SetLimits(name, lo, up)`.
Drops `m.fmin` and clears `m.minos_errors`. Returns `m` for chaining.

`lo` and `up` may each be a `Real`, `nothing`, or `±Inf` — the latter
two are stored as `NaN` (the "absent bound" sentinel), so passing
`(nothing, 10.0)` makes `par` upper-bounded only, and
`(nothing, nothing)` is equivalent to [`remove_limits!`](@ref). When
both are finite Reals, `lo < up` is required (else `ArgumentError`).
"""
set_limits!(m::Minuit, par::AbstractString, lo, up) =
    set_limits!(m, ext_index(_init_params(m), String(par)), lo, up)
function set_limits!(m::Minuit, i::Integer, lo, up)
    _check_par_index(m, i)
    return _replace_one_param!(p -> _build_limits_par(p, lo, up), m, Int(i))
end

"""
    remove_limits!(m::Minuit, par::Union{Integer,AbstractString}) -> Minuit

Clear both bounds on parameter `par`. Mirrors C++
`MnUserParameters::RemoveLimits(i)` / `RemoveLimits(name)`. Drops
`m.fmin` and clears `m.minos_errors`. Returns `m` for chaining.

After the call, `m.params.pars[par].lower` and `.upper` are both `NaN`.
"""
remove_limits!(m::Minuit, par::AbstractString) =
    remove_limits!(m, ext_index(_init_params(m), String(par)))
function remove_limits!(m::Minuit, i::Integer)
    _check_par_index(m, i)
    return _replace_one_param!(p -> _build_limits_par(p, nothing, nothing),
                                m, Int(i))
end

"""
    set_upper_limit!(m::Minuit, par::Union{Integer,AbstractString}, hi::Real) -> Minuit

Constrain `par` from ABOVE ONLY: set its upper bound to `hi` and clear
any lower bound, leaving it half-open `(-∞, hi]`. Mirrors C++
`MnUserParameters::SetUpperLimit` → `MinuitParameter::SetUpperLimit`
(`reference/Minuit2_cpp/inc/Minuit2/MinuitParameter.h:123-129`), which
sets `fLoLimValid=false`, `fUpLimValid=true`. Drops `m.fmin` and clears
`m.minos_errors`. Returns `m` for chaining.

NB: clearing the lower bound is the C++ behavior — to instead KEEP an
existing lower bound and add an upper one, use the two-sided
[`set_limits!`](@ref) (or `m.limits[par] = (lo, hi)`). `hi` must be
finite (NaN / ±Inf throw `ArgumentError`); use [`remove_limits!`](@ref)
to drop a bound.
"""
set_upper_limit!(m::Minuit, par::AbstractString, hi::Real) =
    set_upper_limit!(m, ext_index(_init_params(m), String(par)), hi)
function set_upper_limit!(m::Minuit, i::Integer, hi::Real)
    _check_par_index(m, i)
    isfinite(Float64(hi)) ||
        throw(ArgumentError("set_upper_limit!: upper bound must be finite, got $hi"))
    # C++ SetUpperLimit clears the lower bound (fLoLimValid=false).
    return _replace_one_param!(p -> _build_limits_par(p, nothing, hi),
                                m, Int(i))
end

"""
    set_lower_limit!(m::Minuit, par::Union{Integer,AbstractString}, lo::Real) -> Minuit

Constrain `par` from BELOW ONLY: set its lower bound to `lo` and clear
any upper bound, leaving it half-open `[lo, +∞)`. Mirrors C++
`MnUserParameters::SetLowerLimit` → `MinuitParameter::SetLowerLimit`
(`reference/Minuit2_cpp/inc/Minuit2/MinuitParameter.h:131-137`), which
sets `fLoLimValid=true`, `fUpLimValid=false`. Drops `m.fmin` and clears
`m.minos_errors`. Returns `m` for chaining.

NB: clearing the upper bound is the C++ behavior — to instead KEEP an
existing upper bound and add a lower one, use the two-sided
[`set_limits!`](@ref) (or `m.limits[par] = (lo, hi)`). `lo` must be
finite (NaN / ±Inf throw `ArgumentError`); use [`remove_limits!`](@ref)
to drop a bound.
"""
set_lower_limit!(m::Minuit, par::AbstractString, lo::Real) =
    set_lower_limit!(m, ext_index(_init_params(m), String(par)), lo)
function set_lower_limit!(m::Minuit, i::Integer, lo::Real)
    _check_par_index(m, i)
    isfinite(Float64(lo)) ||
        throw(ArgumentError("set_lower_limit!: lower bound must be finite, got $lo"))
    # C++ SetLowerLimit clears the upper bound (fUpLimValid=false).
    return _replace_one_param!(p -> _build_limits_par(p, lo, nothing),
                                m, Int(i))
end

# ─────────────────────────────────────────────────────────────────────────────
# Bulk setters — share the per-parameter `_build_*_par` validation +
# construction helpers, then commit ALL changes in a single
# `_replace_all_params!` call. This preserves exception-atomicity (if
# any element's validation fails, `m` is untouched — matches the pre-M3
# semantics) AND guarantees identical validation rules to the
# per-parameter mutators above (a single point of truth via the build
# helpers).
# ─────────────────────────────────────────────────────────────────────────────

function _bulk_set_values!(m::Minuit, vals::AbstractVector)
    Base.require_one_based_indexing(vals)
    n = n_pars(_init_params(m))
    length(vals) == n ||
        throw(DimensionMismatch("expected $n values, got $(length(vals))"))
    new_pars = _mutation_base_pars(m)
    @inbounds for i in 1:n
        new_pars[i] = _build_value_par(new_pars[i], vals[i])
    end
    _replace_all_params!(m, new_pars)
    return nothing
end

function _bulk_set_errors!(m::Minuit, errs::AbstractVector)
    Base.require_one_based_indexing(errs)
    n = n_pars(_init_params(m))
    length(errs) == n ||
        throw(DimensionMismatch("expected $n values, got $(length(errs))"))
    new_pars = _mutation_base_pars(m)
    @inbounds for i in 1:n
        new_pars[i] = _build_error_par(new_pars[i], errs[i])
    end
    _replace_all_params!(m, new_pars)
    return nothing
end

function _bulk_set_fixed!(m::Minuit, fx::AbstractVector)
    Base.require_one_based_indexing(fx)
    n = n_pars(_init_params(m))
    length(fx) == n ||
        throw(DimensionMismatch("expected $n fixed flags, got $(length(fx))"))
    new_pars = _mutation_base_pars(m)
    @inbounds for i in 1:n
        new_pars[i] = _build_fixed_par(new_pars[i], Bool(fx[i]))
    end
    _replace_all_params!(m, new_pars)
    return nothing
end

function _bulk_set_limits!(m::Minuit, lim::AbstractVector)
    Base.require_one_based_indexing(lim)
    n = n_pars(_init_params(m))
    length(lim) == n ||
        throw(DimensionMismatch("expected $n limit tuples, got $(length(lim))"))
    new_pars = _mutation_base_pars(m)
    @inbounds for i in 1:n
        l = lim[i]
        new_pars[i] = if l === nothing
            _build_limits_par(new_pars[i], nothing, nothing)
        else
            lo_raw, up_raw = l
            _build_limits_par(new_pars[i], lo_raw, up_raw)
        end
    end
    _replace_all_params!(m, new_pars)
    return nothing
end

function Base.propertynames(m::Minuit, ::Bool = false)
    return (:fcn, :params, :fmin, :minos_errors, :prec, :cfwg,
            :strategy, :tol, :print_level, :n_passes, :ndata,
            # NativeMinuit-native
            :values, :errors, :fval, :edm, :nfcn, :valid,
            :covariance, :ndim, :npar,
            # IMinuit.jl-compatible aliases
            :ncalls, :is_valid, :parameters, :fixed, :limits,
            :errordef, :up, :merrors, :accurate,
            :matrix, :nfit, :ngrad)
end

# ─────────────────────────────────────────────────────────────────────────────
# IMinuit.jl-compatible no-bang method aliases.
#
# In IMinuit.jl (which wraps Python iminuit), the convention is that
# `migrad(f)` mutates `f` in place and returns it. NativeMinuit's native
# style uses `migrad!(m)` (Julia idiom). The aliases below let
# existing IMinuit.jl code run unchanged.
# ─────────────────────────────────────────────────────────────────────────────

"""
    migrad(m::Minuit; ncall=nothing, resume=true, precision=nothing,
                       strategy=m.strategy, tol=m.tol,
                       iterate=5, use_simplex=true, multistart=false) -> Minuit

IMinuit.jl-compatible alias for [`migrad!`](@ref). Mutates `m.fmin`
and returns `m`. The `ncall` / `resume` / `precision` kwargs are
accepted for IMinuit.jl interface parity:

  - `ncall::Union{Integer,Nothing}` ≡ `maxfcn` cap (default uses
    NativeMinuit's `200 + 100·n + 5·n²` formula).
  - `resume::Bool=true` — if `false`, start from the stored configuration.
    The previous fit is replaced once a new result is available.
  - `precision::Union{Real,Nothing}` — override the `MachinePrecision`
    `eps` value (rarely used).

`strategy` and `tol` default to whatever the user stored on `m`
(settable via `m.strategy = ...`, `m.tol = ...`). The constructor
default is `Strategy(1)` — matching iminuit's `Minuit`-class default and
C++ Minuit2's `MnStrategy()` — for both numerical and analytical/AD
(`grad=`) FCNs. Override per call with `strategy=...`, or set
`m.strategy = ...` once before the first migrad.

`iterate`, `use_simplex` and `multistart` are threaded through to
[`migrad!`](@ref) unchanged: by default (`use_simplex=true`) the retry is
iminuit's — every retry pass at `Strategy(2)`, preceded by a plain Simplex —
and `multistart=true` selects NativeMinuit's perturbed-multistart extension.
"""
function migrad(m::Minuit;
                 ncall::Union{Integer,Nothing} = nothing,
                 resume::Bool = true,
                 precision::Union{Real,Nothing} = nothing,
                 strategy::Union{Strategy,Integer} = m.strategy,
                 tol::Real = m.tol,
                 iterate::Integer = 5,
                 use_simplex::Bool = true,
                 multistart::Bool = false)
    old_precision = m.prec
    precision === nothing || (m.prec = MachinePrecision(Float64(precision)))
    try
        return migrad!(m; strategy = strategy, tol = tol, maxfcn = ncall,
                       iterate = iterate, resume = resume, use_simplex = use_simplex,
                       multistart = multistart)
    catch
        precision === nothing || (m.prec = old_precision)
        rethrow()
    end
end

"""
    hesse(m::Minuit; strategy=m.strategy, maxcall=0) -> Minuit

IMinuit.jl-compatible: re-run a full numerical HESSE at the current
converged minimum to refresh the covariance matrix. `strategy` defaults
to the stored `m.strategy`, as in iminuit (`MnHesse(self.strategy)`);
the HESSE calls are added to `m.nfcn`.

Typical use: a fast Strategy(0) MIGRAD leaves the inverse-Hessian
as a DFP approximation, which is usually accurate but can drift in
ill-conditioned valleys. `hesse(m)` recomputes the full 2nd-derivative
Hessian numerically (mirrors `MnHesse` invoked standalone in C++)
and updates `m.fmin` in place with the refined `ext_covariance` and
`ext_errors`.

Strategy(1) is the `Minuit` constructor default; Strategy(2) is more
accurate but slower. The `maxcall` argument is accepted for IMinuit.jl
parity but currently unused (the HESSE implementation has its own
budget logic).

Internally:
  1. Take `m.fmin.internal.state` (the converged internal-coord state).
  2. Call `NativeMinuit.hesse(cf_internal, state, strategy)` to refresh
     `state.error.inv_hessian` via numerical 2nd derivatives.
  3. Re-run the same int→ext Jacobian + `Int2extError` machinery used
     in `migrad(cf, params)` to rebuild `ext_covariance` + `ext_errors`.
  4. Wrap a fresh `BoundedFunctionMinimum` and overwrite `m.fmin`.

Returns `m` for chaining.
"""
function hesse(m::Minuit; strategy::Union{Strategy,Integer} = m.strategy,
                           maxcall::Integer = 0,
                           print_level::Integer = m.print_level)
    m.fmin === nothing &&
        throw(ArgumentError("Call `migrad(m)` before `hesse(m)`"))
    _check_fit_errordef(m)
    # Accept a bare Integer strategy for parity with `Minuit(...)`.
    strategy = strategy isa Strategy ? strategy : Strategy(Int(strategy))
    bfm = m.fmin

    # Refresh the internal-coord Hessian. Thread the per-parameter bound
    # flags so the diagonal step clamp (C++ MnHesse.cxx:160-167, 194-195)
    # fires for bounded parameters — `bfm.internal.state` is in INTERNAL
    # (transformed) coordinates, exactly the frame the C++ clamp targets.
    new_state = NativeMinuit.hesse(bfm.internal_cf, bfm.internal.state, strategy;
                                 prec = m.prec,
                                 has_limits = NativeMinuit._has_limits_internal(bfm.params),
                                 print_level = print_level)

    # Wrap into a fresh FunctionMinimum reflecting the CURRENT covariance
    # state, not the union of historical states. iminuit's semantics is
    # "the cov is whatever HESSE just produced" — a successful HESSE
    # MUST be able to clear an earlier `made_pos_def` / `hesse_failed` /
    # `is_valid=false` flag, otherwise users can never recover state
    # after a transient setback without re-migrad'ing.
    #
    # `reached_call_limit` and `above_max_edm` ARE genuinely sticky
    # (they describe the MIGRAD convergence run that led to this state)
    # — keep them.
    hesse_now_failed = NativeMinuit.hesse_failed(new_state.error) ||
                        NativeMinuit.invert_failed(new_state.error)
    made_pos_def_now = NativeMinuit.is_made_pos_def(new_state.error)
    # `is_valid` is recomputed from the new HESSE outcome (covariance
    # validity per `is_valid(error)`) AND the genuinely sticky MIGRAD
    # convergence flags (`reached_call_limit`, `above_max_edm` describe
    # how MIGRAD ran, not the current covariance — those don't change
    # under hesse).
    # P6: `nonfinite_fval` is sticky like the convergence flags — HESSE
    # never moves the point, so a non-finite incumbent fval stays
    # non-finite (and the fit stays invalid). `n_nonfinite_calls`
    # likewise describes the MIGRAD run that produced this state.
    new_err_valid = NativeMinuit.is_valid(new_state.error)
    new_is_valid  = new_err_valid &&
                    !bfm.internal.reached_call_limit &&
                    !bfm.internal.above_max_edm &&
                    !bfm.internal.nonfinite_fval
    new_fmin_int = FunctionMinimum(new_state, bfm.internal.seed,
                                     bfm.internal.up;
                                     is_valid = new_is_valid,
                                     reached_call_limit = bfm.internal.reached_call_limit,
                                     above_max_edm = bfm.internal.above_max_edm,
                                     hesse_failed = hesse_now_failed,
                                     made_pos_def = made_pos_def_now,
                                     nonfinite_fval = bfm.internal.nonfinite_fval,
                                     n_nonfinite_calls = bfm.internal.n_nonfinite_calls)

    # Rebuild external view via the shared helper. Use bfm.internal.up
    # (the value attached to the internal-coord FM, set at migrad time)
    # rather than m.fcn.up — these are normally equal but m.fcn is
    # mutable in principle; bfm.internal.up is the value the internal
    # state actually corresponds to.
    ext_values, ext_errors_vec, ext_cov_mat =
        NativeMinuit._internal_to_external_results(new_fmin_int, bfm.params,
                                                bfm.internal.up)

    # HESSE refines the same minimum. The existing MINOS intervals and retry
    # and MINOS calls still belong to this fit.
    setfield!(m, :fmin, BoundedFunctionMinimum(
        new_fmin_int, bfm.params, ext_values, ext_errors_vec, ext_cov_mat,
        bfm.internal_cf,
    ))
    return m
end

"""
    minos(m::Minuit, var=nothing; sigma=1, maxcall=0, kwargs...) -> Minuit

IMinuit.jl-compatible alias for [`minos!`](@ref). When `var` is `nothing`,
runs MINOS on all free parameters. `var` may be an integer index, a
String/Symbol name, or a `Vector` of either.

The `sigma` kwarg (confidence level in σ-units) is threaded through
the MnFunctionCross `up · sigma²` scaling (P5 — see
[`function_cross`](@ref) for details). At sigma=1 the behavior is
C++-MnMinos-identical; at sigma=k the upper/lower errors correspond
to the k-σ contour. `maxcall` (iminuit, singular) is the call budget of
each inner MIGRAD of the crossing search (Minuit2 passes it to every inner
minimisation; `0` selects its default) and `tol` / `toler` set the
inner-MIGRAD tolerance (`0.5·tol`); both are forwarded via `minos!`.
"""
function minos(m::Minuit, var = nothing;
                sigma::Real = 1, kwargs...)
    sigma > 0 ||
        throw(ArgumentError("MINOS sigma must be positive, got $sigma"))
    if var === nothing
        return minos!(m; sigma = sigma, kwargs...)
    elseif var isa Integer
        return minos!(m, Int(var); sigma = sigma, kwargs...)
    elseif var isa AbstractString || var isa Symbol
        return minos!(m, String(var); sigma = sigma, kwargs...)
    elseif var isa AbstractVector
        for v in var
            minos(m, v; sigma = sigma, kwargs...)
        end
        return m
    else
        throw(ArgumentError("Unsupported `var` type for MINOS: $(typeof(var))"))
    end
end

# ─────────────────────────────────────────────────────────────────────────────
# IMinuit.jl helpers: args(m), matrix(m), reset(m), set_precision(m, p).
# ─────────────────────────────────────────────────────────────────────────────

"""
    args(m::Minuit) -> AbstractVector{Float64}

IMinuit.jl-compatible convenience: returns the current parameter values as a
plain vector. Equivalent to `m.values`.

When the fit was started from a structured coordinate container the result
keeps it, so a model written against named components can be called with
`args(m)` directly (this is what `@plt_best` does).
"""
args(m::Minuit) = copy(m.values)

"""
    matrix(m::Minuit; correlation=false, skip_fixed=true) -> Matrix{Float64}

IMinuit.jl-compatible covariance matrix accessor.

- `correlation=false` (default): returns the external covariance.
- `correlation=true`: returns the correlation matrix `C[i,j] = V[i,j] /
  √(V[i,i]·V[j,j])`.
- `skip_fixed=true` (default): returns the n_free × n_free submatrix
  (the `free_covariance` shape, matching C++ `MnUserParameterState`).
- `skip_fixed=false`: returns the full n_total × n_total matrix with
  zero rows + cols for fixed parameters.

Returns `nothing` if MIGRAD hasn't been called or the covariance is
unavailable.
"""
function matrix(m::Minuit; correlation::Bool = false, skip_fixed::Bool = true)
    m.fmin === nothing && return nothing
    V = skip_fixed ? free_covariance(m.fmin) : ext_covariance(m.fmin)
    V === nothing && return nothing
    Vmat = collect(V)   # ensure Matrix{Float64}, not Symmetric{...}
    if correlation
        n = size(Vmat, 1)
        C = similar(Vmat)
        for j in 1:n, i in 1:n
            denom = sqrt(Vmat[i, i] * Vmat[j, j])
            C[i, j] = denom > 0 ? Vmat[i, j] / denom : 0.0
        end
        return C
    end
    return Vmat
end

"""
    reset(m::Minuit) -> Minuit

IMinuit.jl-compatible: drop any cached MIGRAD/MINOS results so the
next `migrad(m)` starts fresh from the stored config values.
Extends `Base.reset` (which has unrelated methods for IO streams),
so dispatch picks the right one by argument type.

`reset` undoes FITS, not config edits: the stored config holds the
constructor-time initial values only until a mutator edits it —
`set_value!` overwrites one value, and any mutator called while a fit
was cached has committed the then-fitted values (issue #46). Unlike
iminuit's `reset()`, which restores the pristine constructor state,
`reset(m)` returns to the config as last edited.
"""
function Base.reset(m::Minuit)
    m.fmin = nothing
    return m
end

"""
    set_precision(m::Minuit, p::Real) -> Minuit

IMinuit.jl-compatible: override the floating-point precision used by
MIGRAD/HESSE/MINOS. The default `MachinePrecision()` uses `4·eps(Float64)`
(matching C++ Minuit2's `fEpsMac = 4·ε`, audit §14); override only when
fitting with synthetic-precision FCN models.
"""
function set_precision(m::Minuit, p::Real)
    m.prec = MachinePrecision(Float64(p))
    return m
end

# ─────────────────────────────────────────────────────────────────────────────
# Pretty printing
# ─────────────────────────────────────────────────────────────────────────────

# ── Helpers for pretty-print (Phase 3 C1 polish) ─────────────────────────────

"""
    _at_limit_indices(m::Minuit; n_sigma=1.0) -> Vector{Int}

Return external indices of parameters whose converged value sits
within `n_sigma · Hesse_err` of one of their explicit limits. That's
the iminuit-style "the limit is within 1σ of the fit value" test —
when it's true the Hesse/MINOS error is suspect because the sin/sqrt
transform's Jacobian collapses near the boundary, and the 1σ
contour gets cut off by the limit.

Without a usable Hesse error, the threshold is 1% of the bound range for
a two-sided bound or 1% of `max(1, abs(value))` for a one-sided bound.
"""
function _at_limit_indices(m::Minuit; n_sigma::Real = 1.0)
    out = Int[]
    fit = m.fmin
    fit === nothing && return out
    has_covariance = _has_current_covariance(m, fit)
    @inbounds for (i, p) in enumerate(m.params.pars)
        is_fixed(p) && continue
        lower = has_lower_limit(p)
        upper = has_upper_limit(p)
        (lower || upper) || continue
        v = m.values[i]
        e = m.errors[i]
        δ = if has_covariance && isfinite(e) && e > 0
            n_sigma * e
        elseif lower && upper
            0.01 * (p.upper - p.lower)
        else
            0.01 * max(1.0, abs(v))
        end
        hit_lower = lower && (v - p.lower) < δ
        hit_upper = upper && (p.upper - v) < δ
        (hit_lower || hit_upper) && push!(out, i)
    end
    return out
end

# Format a Float64 for the pretty-print table. Uses 4 significant
# digits by default; "─" placeholder for non-applicable cells (fixed
# params' error, missing MINOS, etc.).
_fmt_cell(::Nothing) = "─"
_fmt_cell(x::Float64) = isnan(x) ? "─" : (@sprintf "%.4g" x)
_fmt_cell(x::Real) = _fmt_cell(Float64(x))

# Retain each configured number's precision independently of the step size.
_fmt_initial_cell(x::Real) = string(x)
_fmt_initial_cell(::Nothing) = _fmt_cell(nothing)

function _initial_value_cell(r)
    # The row's symmetric-error field carries the initial step before a fit.
    r.hesse === nothing && return string(r.value)
    return string(r.value, " ± ", r.hesse)
end

# Per-parameter row tuple for the table. Shared by text/plain and HTML
# renderers (Phase 3 C1 (b) + (c)).
#
# Design §3.3 (named hoists): each read of the `m.params` property post-fit
# rebuilds a fresh fit-overlaid `Parameters` (two vector copies + shallow
# par copies). The renderers' per-parameter loops therefore hoist a single
# `ps = m.params` and pass it in; the 2-arg convenience method keeps the
# original call signature for one-off callers.
_param_row_data(m::Minuit, i::Int) = _param_row_data(m, m.params, i)
function _param_row_data(m::Minuit, ps::Parameters, i::Int)
    p = ps.pars[i]
    fixed = is_fixed(p)
    value = m.values[i]
    fit = m.fmin
    has_error = fit === nothing || _has_current_covariance(m, fit)
    hesse_err = !fixed && has_error ? m.errors[i] : nothing
    minos_lo = nothing
    minos_hi = nothing
    minos_lo_at_limit = false
    minos_hi_at_limit = false
    # `minos_ran` distinguishes "MINOS ran for this parameter but both sides
    # failed" (→ the cell shows `invalid`) from "MINOS was not run here" (→
    # the cell shows `—`); see `_split_cells`.
    minos_ran = haskey(m.minos_errors, i)
    if minos_ran
        me = m.minos_errors[i]
        # `lower_valid`/`upper_valid` remain true at `par_limit`, matching
        # iminuit's independent validity and at-limit flags. The corresponding
        # number is a boundary displacement, not a MINOS error; the display
        # formatter uses the `*_at_limit` fields below to keep those distinct.
        minos_lo = me.lower_valid ? me.lower : nothing
        minos_hi = me.upper_valid ? me.upper : nothing
        minos_lo_at_limit = me.lower_par_limit
        minos_hi_at_limit = me.upper_par_limit
    end
    limit_lo = has_lower_limit(p) ? p.lower : nothing
    limit_hi = has_upper_limit(p) ? p.upper : nothing
    return (idx = i, name = p.name, value = value,
            hesse = hesse_err, minos_lo = minos_lo, minos_hi = minos_hi,
            minos_ran = minos_ran,
            minos_lo_at_limit = minos_lo_at_limit,
            minos_hi_at_limit = minos_hi_at_limit,
            limit_lo = limit_lo, limit_hi = limit_hi, fixed = fixed)
end

# ─────────────────────────────────────────────────────────────────────────────
# text/plain — Unicode box-drawn table (Phase 3 C1 (b))
# ─────────────────────────────────────────────────────────────────────────────

function Base.show(io::IO, ::MIME"text/plain", m::Minuit)
    has_fit = m.fmin !== nothing
    if has_fit
        @printf(io, "NativeMinuit.Minuit  fval=%.6g  edm=%s  nfcn=%d\n",
                m.fval, _format_edm(m), m.nfcn)
        chi = _chi2_summary(m)
        if chi !== nothing
            @printf(io, "χ²/ndf = %.4g/%d = %.3g  (p = %.3g)\n",
                    chi.chi2, chi.ndf, chi.ratio, chi.p)
        end
        println(io, _checklist_text(m))
    else
        println(io, "NativeMinuit.Minuit  (not yet minimized)  Call `migrad!(m)`. ",
                "± denotes the initial step size.")
    end

    # The compact table pairs values with initial steps or symmetric Hesse
    # errors. After MINOS, Value, Hesse and MINOS have separate columns.
    # §3.3 named hoist: one fit-overlaid `Parameters` build for the whole
    # table + warning loop, instead of one per parameter.
    ps = m.params
    rows = [_param_row_data(m, ps, i) for i in 1:n_pars(ps)]
    has_minos = has_fit && !isempty(m.minos_errors)
    format_limit = has_fit ? _fmt_cell : _fmt_initial_cell
    if has_minos
        headers = ["#", "Name", "Value", "Hesse", "MINOS", "Limit −", "Limit +", "Fixed"]
        cells = [begin
            vc, hc, mc = _split_cells(r; mode = :text)
            [string(r.idx), r.name, vc, hc, mc,
             _fmt_cell(r.limit_lo), _fmt_cell(r.limit_hi), r.fixed ? "yes" : ""]
        end for r in rows]
    else
        headers = ["#", "Name", "Value", "Limit −", "Limit +", "Fixed"]
        cells = [[
            string(r.idx),
            r.name,
            has_fit ? _value_cell(r; mode = :text) : _initial_value_cell(r),
            format_limit(r.limit_lo),
            format_limit(r.limit_hi),
            r.fixed ? "yes" : "",
        ] for r in rows]
    end
    # The initial table measures terminal columns. The fitted table retains
    # its established character-count convention.
    cell_width = has_fit ? length : textwidth
    widths = [maximum(cell_width(c) for c in [headers[k]; [row[k] for row in cells]])
              for k in 1:length(headers)]
    pad = w -> w + 2

    # Top / mid / bottom border builders
    border(left, mid, right) = string(left,
        join(["─" ^ pad(w) for w in widths], mid), right)
    top    = border("┌", "┬", "┐")
    middle = border("├", "┼", "┤")
    bottom = border("└", "┴", "┘")

    row_str(cs) = string("│",
        join([" " * rpad(c, widths[k]) * " " for (k, c) in enumerate(cs)], "│"),
        "│")

    println(io, top)
    println(io, row_str(headers))
    println(io, middle)
    for row in cells
        println(io, row_str(row))
    end
    println(io, bottom)

    has_fit || return

    # Best-fit proximity warnings. These describe the fitted parameter value,
    # not whether a subsequent MINOS profile scan reached a limit.
    al = _at_limit_indices(m)
    if !isempty(al)
        for i in al
            p = ps.pars[i]
            print(io, "⚠ Best-fit value for parameter `", p.name,
                  "` is close to or at its ")
            v = m.values[i]
            # has_limits(p) is true for one-sided too (it's
            # `has_lower_limit || has_upper_limit`), so the
            # two-sided case must be tested with the explicit AND.
            side = if has_lower_limit(p) && has_upper_limit(p)
                (v - p.lower) < (p.upper - v) ? "lower" : "upper"
            elseif has_upper_limit(p)
                "upper"
            else
                "lower"
            end
            println(io, side, " limit — Hesse/MINOS errors may be unreliable.")
        end
    end

    # Strong-correlation (near-degeneracy) warnings.
    _render_corr_warning_text(io, m)
    # Boundary truncation is distinct from both best-fit proximity and an
    # invalid MINOS computation.
    _render_minos_limit_warning_text(io, m)
    # MINOS-failure warning: a non-converged cross-search falls back to the
    # symmetric HESSE error in the table — flag it so a plain `±` row after
    # `minos!` isn't mistaken for a real symmetric/never-run result.
    _render_minos_warning_text(io, m)
end

# ─────────────────────────────────────────────────────────────────────────────
# text/html — IJulia / Pluto notebook display (Phase 3 C1 (c))
# ─────────────────────────────────────────────────────────────────────────────

# Minimal HTML escaping. We don't pull a dep for this; the entity
# set below is what protects against parameter names containing
# `<`, `>`, `&`, `"`, or `'` from breaking the table markup (or
# enabling code injection in IJulia/Pluto notebook output).
function _html_escape(s::AbstractString)
    out = IOBuffer()
    @inbounds for c in s
        if     c == '&'  print(out, "&amp;")
        elseif c == '<'  print(out, "&lt;")
        elseif c == '>'  print(out, "&gt;")
        elseif c == '"'  print(out, "&quot;")
        elseif c == '\'' print(out, "&#39;")
        else             print(out, c)
        end
    end
    return String(take!(out))
end

function Base.show(io::IO, ::MIME"text/html", m::Minuit)
    print(io, """<div style="font-family:monospace;font-size:0.95em">""")
    has_fit = m.fmin !== nothing
    if has_fit
        @printf(io,
            """<strong>NativeMinuit.Minuit</strong>  fval=%.6g  edm=%s  nfcn=%d<br>""",
            m.fval, _format_edm(m), m.nfcn)
        chi = _chi2_summary(m)
        if chi !== nothing
            @printf(io, """χ²/ndf = %.4g/%d = %.3g&nbsp;&nbsp;(p = %.3g)<br>""",
                    chi.chi2, chi.ndf, chi.ratio, chi.p)
        end
        _render_checklist_html(io, m)
    else
        print(io, "<strong>NativeMinuit.Minuit</strong>  (not yet minimized)  ",
              "Call <code>migrad!(m)</code>. ± denotes the initial step size.")
    end

    has_minos = has_fit && !isempty(m.minos_errors)
    format_limit = has_fit ? _fmt_cell : _fmt_initial_cell
    headers = has_minos ?
        ["#", "Name", "Value", "Hesse", "MINOS", "Limit −", "Limit +", "Fixed"] :
        ["#", "Name", "Value", "Limit −", "Limit +", "Fixed"]
    _open_html_table_scroll(io, "Parameters")
    print(io, """<table style="border-collapse:collapse;margin-top:0.3em">""")
    print(io, "<thead><tr>")
    for h in headers
        print(io, """<th style="border:1px solid #d0d7de;padding:2px 8px;""",
              _HTML_HEADER_COLORS, "\">", h, "</th>")
    end
    print(io, "</tr></thead><tbody>")
    # §3.3 named hoist: one fit-overlaid `Parameters` build for the whole
    # table + warning loop, instead of one per parameter.
    ps = m.params
    for i in 1:n_pars(ps)
        r = _param_row_data(m, ps, i)
        # Parameter `r.name` is user-controlled → escape it. The Value /
        # Hesse / MINOS cells are plain numbers, a "± e" string, or the
        # asymmetric `<sup>/<sub>` markup from the MINOS formatters — that
        # markup is intentional and built only from formatted numbers (no
        # user-controlled text), so it must NOT be escaped. Limit / Fixed
        # cells are numeric or fixed literals and are safe.
        cells = if has_minos
            vc, hc, mc = _split_cells(r; mode = :html)
            [string(r.idx), _html_escape(r.name), vc, hc, mc,
             _fmt_cell(r.limit_lo), _fmt_cell(r.limit_hi), r.fixed ? "yes" : ""]
        else
            value = has_fit ? _value_cell(r; mode = :html) : _initial_value_cell(r)
            [string(r.idx), _html_escape(r.name), value,
             format_limit(r.limit_lo), format_limit(r.limit_hi), r.fixed ? "yes" : ""]
        end
        print(io, "<tr>")
        for (header, c) in zip(headers, cells)
            print(io, """<td style="border:1px solid #d0d7de;padding:2px 8px""")
            header == "Name" && print(io, ";", _HTML_NAME_WHITESPACE)
            print(io, "\">", c, "</td>")
        end
        print(io, "</tr>")
    end
    print(io, "</tbody></table></div>")

    has_fit || return print(io, "</div>")

    # Best-fit proximity warnings. These describe the fitted parameter value,
    # not whether a subsequent MINOS profile scan reached a limit.
    al = _at_limit_indices(m)
    if !isempty(al)
        _open_html_warning(io)
        for i in al
            p = ps.pars[i]
            v = m.values[i]
            # has_limits(p) is true for one-sided too (it's
            # `has_lower_limit || has_upper_limit`), so the
            # two-sided case must be tested with the explicit AND.
            side = if has_lower_limit(p) && has_upper_limit(p)
                (v - p.lower) < (p.upper - v) ? "lower" : "upper"
            elseif has_upper_limit(p)
                "upper"
            else
                "lower"
            end
            print(io, "⚠ Best-fit value for parameter ", _warn_code_chip(p.name),
                  " is close to or at its ", side,
                  " limit — Hesse/MINOS errors may be unreliable.<br>")
        end
        print(io, "</div>")
    end

    # Correlation-matrix heatmap + strong-correlation warnings.
    _render_heatmap_html(io, m)
    _render_corr_warning_html(io, m)
    # Boundary truncation and invalid MINOS computation are separate events.
    _render_minos_limit_warning_html(io, m)
    # MINOS-failure warning (see the text/plain show for the rationale).
    _render_minos_warning_html(io, m)
    print(io, "</div>")
end

# Short one-line repr for `print` / inline display in Vector etc.
Base.show(io::IO, m::Minuit) =
    print(io, "Minuit(", n_pars(_init_params(m)), " params, ",
              m.fmin === nothing ? "not minimized" : "fval=$(m.fval)", ")")
