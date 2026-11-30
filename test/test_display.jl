# SPDX-License-Identifier: LGPL-2.1-or-later

# Tests for the Jupyter-first rich output (src/display.jl): round-to-
# uncertainty formatting, asymmetric MINOS notation, the validity
# checklist, the correlation-matrix heatmap, strong-correlation warnings,
# the χ²/ndf + p-value header, the LaTeX export, and graceful degradation.

using NativeMinuit
using Test

const _D = NativeMinuit   # reach the un-exported display helpers

html(m) = (io = IOBuffer(); show(io, MIME"text/html"(), m); String(take!(io)))
plain(m) = (io = IOBuffer(); show(io, MIME"text/plain"(), m); String(take!(io)))

@testset "display.jl — Jupyter-first rich output" begin

    # ── B: round-to-uncertainty value formatting ─────────────────────────────
    @testset "B: _format_value_uncertainty rounding" begin
        # Error sets the significant figures; value matches the decimal place.
        @test _D._format_value_uncertainty(2.5478, 0.1234) == "2.55 ± 0.12"
        # Common power-of-ten factored out for small magnitudes.
        @test _D._format_value_uncertainty(1.7e-4, 3e-5)   == "(1.7 ± 0.3)e-4"
        @test _D._format_value_uncertainty(123.456, 1.2)   == "123.5 ± 1.2"
        # One significant figure on a 0.5-style error.
        @test _D._format_value_uncertainty(0.0, 0.5)       == "0.0 ± 0.5"

        # Graceful degradation: no usable uncertainty → value alone, no "±".
        for baderr in (0.0, -1.0, Inf, -Inf, NaN)
            s = _D._format_value_uncertainty(100.0, baderr)
            @test !occursin("±", s)
            @test occursin("100", s)
        end
        # Non-finite value never throws and yields no "±".
        @test !occursin("±", _D._format_value_uncertainty(NaN, 1.0))
        @test !occursin("±", _D._format_value_uncertainty(Inf, 1.0))
    end

    # ── D: compact asymmetric MINOS notation ─────────────────────────────────
    @testset "D: _format_value_minos notation per mode" begin
        t = _D._format_value_minos(8.0, -1.05, 1.12; mode = :text)
        @test occursin("+", t) && occursin("/", t) && occursin("−", t)

        h = _D._format_value_minos(8.0, -1.05, 1.12; mode = :html)
        @test occursin("<sup>+", h)
        @test occursin("<sub>−", h)

        l = _D._format_value_minos(8.0, -1.05, 1.12; mode = :latex)
        @test occursin("\\num{", l)
        @test occursin("^{+", l) && occursin("_{-", l)

        # Degrades to a plain value when neither side is a usable error.
        @test !occursin("sup", _D._format_value_minos(8.0, 0.0, 0.0; mode = :html))
    end

    # ── E: self-contained χ² p-value ─────────────────────────────────────────
    @testset "E: _chi2_pvalue against known χ² survival values" begin
        @test isapprox(_D._chi2_pvalue(10.0, 10), 0.4405, atol = 1e-3)
        @test isapprox(_D._chi2_pvalue(20.0, 10), 0.0293, atol = 1e-3)
        @test isapprox(_D._chi2_pvalue(2.0, 10),  0.9963, atol = 1e-3)
        @test isapprox(_D._chi2_pvalue(3.84, 1),  0.0500, atol = 1e-3)  # 1-dof 95%
        # Monotone decreasing in χ² and within [0, 1].
        ps = [_D._chi2_pvalue(c, 5) for c in 1.0:1.0:30.0]
        @test all(0.0 .<= ps .<= 1.0)
        @test issorted(ps; rev = true)
        # Invalid input → NaN, never throws.
        @test isnan(_D._chi2_pvalue(5.0, 0))
        @test isnan(_D._chi2_pvalue(-1.0, 5))
    end

    # ── A quadratic χ² fit with a strongly-correlated parameter pair ─────────
    # A line fit on x far from the origin makes intercept/slope nearly
    # perfectly anticorrelated (ρ ≈ −1), exercising the heatmap, the
    # strong-correlation warning, AND the χ²/ndf line (model_fit sets ndata).
    line(x, p) = p[1] + p[2] * x
    xs = [100.0, 101.0, 102.0, 103.0, 104.0]
    ys = [2.0, 2.1, 2.0, 2.2, 2.1]
    dat = Data(xs, ys, fill(0.05, 5))
    mc = model_fit(line, dat, [0.0, 0.0]; names = ["a", "b"])
    migrad!(mc)

    @testset "E: χ²/ndf + p-value line (ndata auto-populated by model_fit)" begin
        @test mc.ndata == 5
        s = plain(mc)
        @test occursin("χ²/ndf", s)
        @test occursin("p =", s)
        h = html(mc)
        @test occursin("χ²/ndf", h)
    end

    @testset "A: correlation-matrix heatmap (HTML)" begin
        h = html(mc)
        @test occursin("Correlation matrix", h)
        @test occursin("<table", h)
        @test occursin("rgb(", h)          # color-graded cells
        # Row/col headers are the free-parameter names.
        @test occursin("a", h) && occursin("b", h)
    end

    @testset "F: strong-correlation (near-degeneracy) warning" begin
        @test !isempty(_D._strong_corr_pairs(mc))
        @test occursin("strongly correlated", plain(mc))
        @test occursin("strongly correlated", html(mc))
        # Parameter names are rendered as self-contained styled chips (transparent
        # background + amber border + amber text) so they stay legible on dark
        # Jupyter/Pluto/VS Code themes; a bare <code> picks up the renderer's
        # pale default background and washes out (user report, 2026-06).
        @test occursin("<code style=", html(mc))
        # No spurious warning for a well-conditioned, independent fit.
        miquad = Minuit(p -> (p[1] - 1.0)^2 + (p[2] - 2.0)^2, [0.0, 0.0];
                        names = ["u", "v"])
        migrad!(miquad)
        @test isempty(_D._strong_corr_pairs(miquad))
        @test !occursin("strongly correlated", html(miquad))
    end

    @testset "F: MINOS-failure (silent-fallback) warning" begin
        mf = Minuit(p -> (p[1] - 8.0)^2 + (p[2] - 2.0)^2, [7.0, 1.0];
                    names = ["x", "y"])
        migrad!(mf)
        minos!(mf)
        # Clean fit: MINOS validates both sides → NO failure warning, and the
        # table shows the asymmetric form (proves the warning isn't spurious).
        @test isempty(_D._minos_failed(mf))
        @test !occursin("MINOS did not converge", plain(mf))
        @test !occursin("MINOS did not converge", html(mf))

        # Inject an INVALID MINOS for "x" (both sides not validated) — exactly
        # what an unconverged cross-search stores (±σ_HESSE placeholder). The
        # table then falls back to symmetric HESSE; the warning must surface it.
        ix = findfirst(i -> mf.params.pars[i].name == "x", 1:_D.n_pars(mf.params))
        o = mf.minos_errors[ix]
        mf.minos_errors[ix] = _D.MinosError(o.par_idx, o.min_par_value,
            o.upper, o.lower, false, false, false, false, false, false, o.nfcn)
        failed = _D._minos_failed(mf)
        @test length(failed) == 1
        @test failed[1] == ("x", "both")
        p = plain(mf); h = html(mf)
        @test occursin("MINOS did not converge", p)
        @test occursin("`x`", p)
        @test occursin("MINOS did not converge", h)
        # The failed name is a self-contained styled chip (transparent bg +
        # amber border), not a bare <code> that washes out on dark themes.
        @test occursin("<code style=", h)
        @test occursin(">x</code>", h)
        # "y" still validated → stays asymmetric in the table (sup/sub present).
        @test occursin("<sup>+", h)

        # A one-sided failure annotates which side did not converge.
        mf.minos_errors[ix] = _D.MinosError(o.par_idx, o.min_par_value,
            o.upper, o.lower, false, true, false, false, false, false, o.nfcn)
        f2 = _D._minos_failed(mf)
        @test f2 == [("x", "upper")]
        @test occursin("upper side", plain(mf))
    end

    @testset "F: post-MINOS Hesse/MINOS comparison columns" begin
        m = Minuit(p -> (p[1] - 8.0)^2 + (p[2] - 2.0)^2, [7.0, 1.0];
                   names = ["x", "y"])
        migrad!(m)

        # Before MINOS: compact layout — no Hesse / MINOS columns; the Value
        # cell carries the symmetric ± error.
        p0 = plain(m); h0 = html(m)
        @test !occursin("MINOS", p0) && !occursin("Hesse", p0)
        @test occursin("±", p0)
        # (the correlation heatmap also emits <th>, so check the header cells)
        @test !occursin(">Hesse</th>", h0) && !occursin(">MINOS</th>", h0)

        # After MINOS: the table widens — Value | Hesse | MINOS | Limit± | Fixed.
        minos!(m)
        p1 = plain(m); h1 = html(m)
        @test occursin("Hesse", p1) && occursin("MINOS", p1)
        @test occursin(">Hesse</th>", h1) && occursin(">MINOS</th>", h1)
        # The Hesse cell carries the ±; the MINOS cell carries the asymmetry.
        @test occursin("±", p1)
        @test occursin("<sup>+", h1) && occursin("<sub>−", h1)
        # The split-cell helper returns (value, hesse, minos) with the ± on
        # the Hesse cell only and a real number (not "—") for a valid MINOS.
        rx = _D._param_row_data(m, 1)
        vcell, hcell, mcell = _D._split_cells(rx; mode = :text)
        @test !occursin("±", vcell)          # value cell is bare
        @test occursin("±", hcell)           # hesse cell has ±
        @test occursin("+", mcell) && occursin("−", mcell) && mcell != "—"

        # MINOS ran but BOTH sides failed → the cell shows `invalid` (the
        # parameter has an entry, so it is distinguishable from "not run").
        ix = findfirst(i -> m.params.pars[i].name == "x", 1:_D.n_pars(m.params))
        o = m.minos_errors[ix]
        m.minos_errors[ix] = _D.MinosError(o.par_idx, o.min_par_value,
            o.upper, o.lower, false, false, false, false, false, false, o.nfcn)
        _, _, mcell2 = _D._split_cells(_D._param_row_data(m, ix); mode = :text)
        @test mcell2 == _D._MINOS_INVALID
        @test occursin("invalid", plain(m))

        # ONE-sided MINOS: the converged side is published, the failed side is
        # marked `invalid` — not discarded as "—" (regression: dropping the
        # obtained side was incomplete information display).
        m.minos_errors[ix] = _D.MinosError(o.par_idx, o.min_par_value,
            o.upper, o.lower, false, true, false, false, false, false, o.nfcn)  # upper failed, lower OK
        rsp = _D._param_row_data(m, ix)
        _, _, mt = _D._split_cells(rsp; mode = :text)
        _, _, mh = _D._split_cells(rsp; mode = :html)
        @test mt != "—"
        @test occursin("invalid", mt) && occursin("−", mt)   # upper invalid, lower value
        @test !occursin("+", mt)                              # no converged upper magnitude
        @test occursin("invalid", mh) && occursin("<sub>−", mh)
        @test occursin("invalid", plain(m))
        # Mirror case: lower failed, upper OK.
        m.minos_errors[ix] = _D.MinosError(o.par_idx, o.min_par_value,
            o.upper, o.lower, true, false, false, false, false, false, o.nfcn)
        _, _, mt2 = _D._split_cells(_D._param_row_data(m, ix); mode = :text)
        @test occursin("+", mt2) && occursin("invalid", mt2) && !occursin("−", mt2)

        # NOT run for a parameter (no entry) → "—", distinct from a both-failed
        # `invalid`. Run MINOS on only one of two free params; the table is
        # still widened (m.minos_errors is non-empty) and the un-run param's
        # MINOS cell is "—".
        mnr = Minuit(p -> (p[1] - 8.0)^2 + (p[2] - 2.0)^2, [7.0, 1.0];
                     names = ["x", "y"])
        migrad!(mnr); minos!(mnr, "x")          # only x
        iy = findfirst(i -> mnr.params.pars[i].name == "y", 1:_D.n_pars(mnr.params))
        ry = _D._param_row_data(mnr, iy)
        @test ry.minos_ran == false
        _, _, mcy = _D._split_cells(ry; mode = :text)
        @test mcy == "—"
        # x DID run and converged → asymmetric, not "—"/"invalid".
        _, _, mcx = _D._split_cells(_D._param_row_data(mnr, 1); mode = :text)
        @test occursin("+", mcx) && occursin("−", mcx)

        # A fixed parameter has blank Hesse / MINOS cells (not "—").
        mfix = Minuit(p -> (p[1] - 1.0)^2 + (p[2] - 2.0)^2 + (p[3] - 3.0)^2,
                      [0.0, 0.0, 0.0]; names = ["a", "b", "cc"], fixed = [false, false, true])
        migrad!(mfix); minos!(mfix)
        rfix = _D._param_row_data(mfix, 3)
        vcf, hcf, mcf = _D._split_cells(rfix; mode = :text)
        @test hcf == "" && mcf == ""
    end

    # ── C: validity checklist ────────────────────────────────────────────────
    @testset "C: validity checklist chips" begin
        checks = _D._validity_checks(mc)
        @test length(checks) == 5
        @test all(c -> c.status in (:ok, :warn, :bad, :info, :unavailable), checks)
        labels = [c.label for c in checks]
        @test "Valid minimum" in labels
        @test (label = "EDM estimate available", status = :info) in checks
        @test "Covariance accurate" in labels
        h = html(mc)
        @test occursin("Valid minimum", h)
        @test occursin("#1a7f37", h)       # green chip for a passing check
        p = plain(mc)
        @test occursin("[✓ Valid minimum]", p)
    end

    @testset "Unavailable fit diagnostics" begin
        f(p) = (p[1] - 0.5)^2 + (p[2] - p[1] / 3)^2
        for estimate! in (simplex, m -> scan(m, 1))
            m = Minuit(f, [0.1, 0.1]; errors = [0.05, 0.09])
            estimate!(m)
            @test m.covariance === nothing
            @test !m.accurate
            for output in (plain(m), html(m))
                @test occursin("Covariance unavailable", output)
                @test occursin("EDM status unavailable", output)
                @test occursin("edm=—", output)
                @test !occursin("±", output)
            end
            @test !occursin("±", plain(m.fmin))
            @test occursin("edm=—", repr(m.fmin.internal))
            @test occursin("EDM status unavailable", plain(m.fmin.internal))
        end

        bad = Minuit(x -> NaN, [0.5, -0.01])
        @test_logs (:warn, r"non-finite") migrad!(bad; iterate = 1, use_simplex = false)
        @test isnan(bad.edm)
        for output in (plain(bad), html(bad), plain(bad.fmin.internal))
            @test occursin("EDM status unavailable", output)
        end

        # An analytic seed may retain finite step-derived curvature and a
        # zero EDM even when the incumbent objective is undefined.
        nonfinite_f(p) = p[1] == 0 ? Inf : p[1]^2
        analytic_g(p) = [2 * p[1]]
        analytic = Minuit(nonfinite_f, [0.0]; grad = analytic_g,
                          strategy = 0, check_gradient = false)
        @test_logs (:warn, r"non-finite") migrad!(analytic; iterate = 1, use_simplex = false)
        @test analytic.covariance !== nothing && analytic.edm == 0
        @test !analytic.valid && !analytic.accurate
        for output in (plain(analytic), html(analytic), plain(analytic.fmin), plain(analytic.fmin.internal))
            @test occursin("EDM status unavailable", output)
            @test !occursin("±", output)
        end
        @test _D._param_row_data(analytic, 1).hesse === nothing
    end

    @testset "Covariance quality and EDM provenance" begin
        # Reflection and contraction both fail, leaving a nonzero Simplex
        # spread without exhausting the call budget.
        trap(p) = p[1] == 0.0 ? 0.0 : p[1] == 1.0 ? 1.0 : 2.0
        stopped = Minuit(trap, [0.0]; errors = [1.0])
        simplex(stopped)
        @test stopped.fmin.internal.above_max_edm && !stopped.fmin.internal.reached_call_limit
        @test stopped.edm > 0 && stopped.covariance === nothing
        @test (label = "Minimizer missed EDM/spread goal", status = :warn) in
              _D._validity_checks(stopped)
        for output in (plain(stopped), html(stopped), plain(stopped.fmin), plain(stopped.fmin.internal))
            @test occursin("Minimizer missed EDM/spread goal", output)
        end
        @test occursin("edm=—", plain(stopped))

        failed = Minuit(p -> 1.0, [0.1]; errors = [0.1])
        scan(failed, 1; low = -0.1, high = 0.1, maxsteps = 5)
        hesse!(failed)
        @test failed.covariance !== nothing && failed.fmin.internal.hesse_failed
        @test !failed.accurate && failed.edm == 0.0
        @test _D._param_row_data(failed, 1).hesse === nothing
        for output in (plain(failed), html(failed), plain(failed.fmin.internal))
            @test occursin("Covariance unreliable", output)
            @test occursin("EDM status unavailable", output)
        end
        @test !occursin("±", plain(failed.fmin))
        @test occursin(r"edm:\s+—", plain(failed.fmin))
        @test occursin(r"EDM = —", plain(failed.fmin.internal))

        off_minimum = Minuit(p -> p[1]^2, [0.3]; errors = [0.1])
        scan(off_minimum, 1; low = 0.2, high = 0.4, maxsteps = 5)
        hesse!(off_minimum)
        @test off_minimum.edm ≈ 0.04 atol = 1e-6

        limited = Minuit(p -> (p[1] - 1)^2, [0.0]; errors = [0.1], strategy = 0)
        migrad!(limited; maxfcn = 1, iterate = 1, use_simplex = false)
        @test limited.fmin.internal.reached_call_limit && limited.edm > 0.5
        for m in (off_minimum, limited)
            @test (label = "EDM estimate available", status = :info) in _D._validity_checks(m)
            for output in (plain(m), html(m), plain(m.fmin.internal))
                @test occursin("EDM estimate available", output)
                @test !occursin("Goal:", output)
            end
        end

        singular = Minuit(p -> (p[1] + p[2])^2, zeros(2); errors = fill(0.1, 2), strategy = 2)
        migrad!(singular; iterate = 1, use_simplex = false)
        @test _D.is_made_pos_def(singular.fmin.internal.state.error)
        @test occursin("Covariance forced pos-def", plain(singular.fmin.internal))

        seed = Minuit(p -> p[1]^2 + p[2]^2 + 1.8 * p[1] * p[2], zeros(2);
                      errors = fill(0.1, 2), strategy = 0)
        migrad!(seed; iterate = 1, use_simplex = false)
        @test abs(seed.covariance[1, 2]) < 1e-6
        for m in (singular, seed)
            @test m.covariance !== nothing && !m.accurate
            for output in (plain(m), html(m))
                @test occursin("Covariance unreliable", output)
            end
            @test occursin("covariance: unreliable", plain(m.fmin))
        end

        # An exact inverse-Hessian seed can overflow when converted to the
        # covariance at a large, finite error definition.
        overflow = migrad(CostFunction(p -> p[1]^2 / 200, 1e307), [0.0], [0.1];
                          strategy = Strategy(0), prior_cov = [100.0;;])
        @test is_valid(overflow) && isinf(_D.covariance(overflow)[1, 1])
        @test occursin("Covariance unreliable", plain(overflow))
    end

    @testset "One-sided limits with no covariance" begin
        for (target, limit, search, side, bound) in (
            (1.0, (nothing, 0.5), (0.0, 1.0), "upper", "(-∞, 0.5]"),
            (-1.0, (-0.5, nothing), (-1.0, 0.0), "lower", "[-0.5, ∞)"),
        )
            m = Minuit(p -> (p[1] - target)^2, [0.0]; name = ["bounded"],
                       limit_bounded = limit, error = 0.0)
            scan(m, 1; low = search[1], high = search[2])
            @test m.covariance === nothing && m.errors[1] == 0.0
            @test m.values[1] == copysign(0.5, target)
            @test occursin(bound, plain(m.fmin))
            for output in (plain(m), html(m))
                @test occursin("close to or at its $side limit", output)
                @test !occursin("parameters away from limits", output)
            end
        end
    end

    @testset "HTML MINOS copyable notation" begin
        copied(markup) = replace(markup, r"</?(?:sup|sub)>" => "")
        for (value, lo, hi, upper_at_limit) in (
            (300_000.0, -111.0, 104.0, false),
            (0.001, -0.0002, 0.0003, false),
            (0.5, -1.0, 0.3, true),
            (8.0, -1.0, nothing, false),
        )
            text = _D._format_minos_err(value, lo, hi; upper_at_limit)
            rich = _D._format_minos_err(value, lo, hi; upper_at_limit, mode = :html)
            @test copied(rich) == text
        end
        text = _D._format_value_minos(300_000.0, -110.0, 100.0)
        rich = _D._format_value_minos(300_000.0, -110.0, 100.0; mode = :html)
        @test copied(rich) == text

        row = (value = 0.001, hesse = 0.0002, fixed = false,
               minos_lo = -0.0002, minos_hi = 0.0003,
               minos_lo_at_limit = false, minos_hi_at_limit = false, minos_ran = true)
        text_cells = _D._split_cells(row)
        @test occursin("e-", text_cells[1]) && occursin("e-", text_cells[2])
        @test map(copied, _D._split_cells(row; mode = :html)) == text_cells
    end

    # ── D + sup/sub in the live HTML table after MINOS ───────────────────────
    @testset "D: asymmetric MINOS renders as sup/sub in the table" begin
        mq = Minuit(p -> (p[1] - 8.0)^2 + (p[2] - 2.0)^2, [7.0, 1.0];
                    names = ["x", "y"])
        migrad!(mq)
        minos!(mq)
        h = html(mq)
        @test occursin("<sup>+", h)
        @test occursin("<sub>−", h)
        # Without MINOS, the Value column shows the symmetric Hesse "± ".
        mh = Minuit(p -> (p[1] - 8.0)^2 + (p[2] - 2.0)^2, [7.0, 1.0];
                    names = ["x", "y"])
        migrad!(mh)
        @test occursin("±", html(mh))
        @test !occursin("<sup>+", html(mh))
    end

    # ── G: LaTeX export ──────────────────────────────────────────────────────
    @testset "G: to_latex(m) booktabs + siunitx" begin
        m3 = Minuit(p -> sum(abs2, p .- [1.0, 2.0, 3.0]), [0.0, 0.0, 0.0];
                    names = ["p1", "p2", "p3"])
        migrad!(m3)
        lx = to_latex(m3)
        @test occursin("\\begin{tabular}", lx)
        @test occursin("\\toprule", lx) && occursin("\\bottomrule", lx)
        @test occursin("\\num{", lx)
        # Round-trips the parameter count (one \num value cell per parameter).
        @test count("\\num{", lx) >= 3
        @test count(" \\\\\n", lx) == 4   # header row + 3 parameter rows

        # Asymmetric MINOS becomes \num{x}^{+hi}_{-lo}.
        mq = Minuit(p -> (p[1] - 8.0)^2 + (p[2] - 2.0)^2, [7.0, 1.0];
                    names = ["x", "y"])
        migrad!(mq); minos!(mq)
        lxm = to_latex(mq)
        @test occursin("^{+", lxm) && occursin("_{-", lxm)

        # Options: plain numbers + \hline rules + table float.
        lp = to_latex(m3; siunitx = false, booktabs = false,
                       caption = "Fit", label = "tab:fit")
        @test !occursin("\\num{", lp)
        @test occursin("\\hline", lp)
        @test occursin("\\begin{table}", lp) && occursin("\\caption{Fit}", lp)

        # to_latex(::MinosError) for inline use.
        e = mq.merrors["x"]
        es = to_latex(e)
        @test occursin("^{+", es) && occursin("_{-", es)
    end

    # ── Security: HTML-escape user-controlled parameter names everywhere ─────
    @testset "HTML injection safety (param names escaped)" begin
        nasty = "a<b&\"x"
        mu = Minuit(p -> (p[1] - 1.0)^2 + (p[2] - 2.0)^2, [0.0, 0.0];
                    names = [nasty, "z"])
        migrad!(mu)
        h = html(mu)
        # Raw special chars must not survive into the markup.
        @test !occursin("a<b", h)
        @test !occursin("a&\"", h)
        # Escaped forms appear (table cell AND heatmap header).
        @test occursin("a&lt;b", h)
        @test occursin("&amp;", h)
        @test occursin("&quot;", h)
        # LaTeX export escapes its own specials (underscore is the classic one).
        ml = Minuit(p -> (p[1] - 1.0)^2, [0.0]; names = ["m_pi"])
        migrad!(ml)
        @test occursin("m\\_pi", to_latex(ml))
    end

    @testset "HTML preserves parameter whitespace and header contrast" begin
        f(p) = (p[1] + p[2] - 3)^2 + 0.001 * (p[1] - p[2] + 1)^2
        m = Minuit(f, [0.0, 0.0]; names = ["a b", "a  b"])
        initial = html(m)
        migrad!(m)
        fitted = html(m)
        @test count("overflow-x:auto", initial) == 1
        @test count("overflow-x:auto", fitted) == 2
        for output in (initial, fitted)
            for name in ("a b", "a  b")
                cell = Regex("<td style=\"[^\"]*white-space:break-spaces[^\"]*\">$name</td>")
                @test occursin(cell, output)
            end
            headers = collect(eachmatch(r"<th style=\"([^\"]+)\">([^<]+)</th>", output))
            @test !isempty(headers)
            @test all(h -> occursin("background:#f6f8fa;color:#24292f", h.captures[1]), headers)
        end
        @test occursin("strongly correlated", fitted)
        for name in ("a b", "a  b")
            header = Regex("<th style=\"[^\"]*white-space:break-spaces[^\"]*\">$name</th>")
            warning = Regex("<code style=\"[^\"]*white-space:break-spaces\">$name</code>")
            @test length(collect(eachmatch(header, fitted))) == 2
            @test occursin(warning, fitted)
        end
    end

    @testset "Initial parameter table" begin
        calls = Ref(0)
        function objective(p)
            calls[] += 1
            return (p[1] - 1)^2 + (p[2] - 2)^2 + p[3]^2 + p[4]^2
        end
        fixed_name = "质量参数<a&b"
        m = Minuit(objective, [0.000125, 1.0, 0.75, 0.0];
                   names = ["lower", "upper", "bounded", fixed_name],
                   limits = [(0.0, Inf), (-Inf, 10.0), (0.7, 0.8), nothing])
        m.errors["lower"] = 0.25
        m.fixed[fixed_name] = true

        calls_before = calls[]
        t, h = plain(m), html(m)
        @test m.fmin === nothing
        @test calls[] == calls_before
        for output in (t, h)
            @test occursin("not yet minimized", output)
            @test occursin("migrad!(m)", output)
            @test occursin("initial step size", output)
            @test !any(label -> occursin(label, output),
                       ("fval=", "Valid minimum", "Correlation matrix", "MINOS", "⚠"))
        end

        expected = [
            ["#", "Name", "Value", "Limit −", "Limit +", "Fixed"],
            ["1", "lower", "0.000125 ± 0.25", "0.0", "─", ""],
            ["2", "upper", "1.0 ± 0.1", "─", "10.0", ""],
            ["3", "bounded", "0.75 ± 0.1", "0.7", "0.8", ""],
            ["4", fixed_name, "0.0", "─", "─", "yes"],
        ]
        text_table = split(chomp(t), '\n')[2:end]
        @test allequal(textwidth.(text_table))
        text_rows = [strip.(split(line, '│')[2:end-1])
                     for line in text_table if startswith(line, '│')]
        @test text_rows == expected
        expected[end][2] = "质量参数&lt;a&amp;b"
        html_rows = [[cell.captures[1] for cell in eachmatch(r"<t[dh][^>]*>(.*?)</t[dh]>", row.match)]
                     for row in eachmatch(r"<tr>.*?</tr>", h)]
        @test html_rows == expected
        @test endswith(h, "</table></div></div>")

        migrad!(m)
        @test occursin("fval=", plain(m)) && occursin("fval=", html(m))
        reset(m)
        @test (plain(m), html(m)) == (t, h)
    end

    # ── Graceful degradation at every stage ──────────────────────────────────
    @testset "graceful degradation" begin
        # Single free parameter: no heatmap, no correlation warning.
        m1 = Minuit(x -> (x[1] - 3.0)^2, [0.0]; names = ["p"])
        migrad!(m1)
        @test isnothing(matrix(m1; correlation = true)) ||
              size(matrix(m1; correlation = true), 1) < 2
        @test !occursin("Correlation matrix", html(m1))
        @test !occursin("strongly correlated", html(m1))
        @test occursin("Valid minimum", html(m1))   # checklist still shown

        # No covariance (pre-migrad): heatmap/warning helpers no-op cleanly.
        m2 = Minuit(x -> (x[1] - 1.0)^2, [0.0])
        @test matrix(m2; correlation = true) === nothing
        @test isempty(_D._strong_corr_pairs(m2))

        # ndata unknown → no χ²/ndf line; likelihood fit (errordef ≠ 1) with
        # ndata set still suppresses it.
        @test _D._chi2_summary(m1) === nothing          # ndata unset
        ml = Minuit(x -> (x[1] - 1.0)^2, [0.0]); ml.errordef = 0.5
        migrad!(ml); ml.ndata = 10
        @test _D._chi2_summary(ml) === nothing          # likelihood, not χ²
        @test !occursin("χ²/ndf", plain(ml))

        # Fixed parameter renders (value-only cell, no error) without error.
        mf = Minuit(x -> (x[1] - 1.0)^2 + (x[2] - 2.0)^2, [0.0, 0.0];
                    names = ["a", "b"], fixed = [true, false])
        migrad!(mf)
        @test occursin("yes", plain(mf))
        @test occursin("(fixed)", to_latex(mf))
    end

    # ── ndata property plumbing ──────────────────────────────────────────────
    @testset "ndata property: set / clear / coerce / introspect" begin
        m = Minuit(x -> (x[1] - 1.0)^2, [0.0])
        @test m.ndata === nothing
        m.ndata = 42
        @test m.ndata == 42
        m.ndata = 7.0          # coerced to Int
        @test m.ndata === 7
        m.ndata = nothing
        @test m.ndata === nothing
        @test :ndata in propertynames(m)
    end

    # ── Pathological magnitude gaps stay bounded (code-review findings) ───────
    @testset "extreme value/error magnitude gaps are bounded" begin
        # A tiny-but-finite error against an O(1) value must NOT explode into a
        # ~300-digit fixed-point string; it stays short and never throws.
        for (v, e) in ((1.0, 1e-300), (1.0, 1e300), (1e300, 1.0), (1e-300, 1e-302))
            s = _D._format_value_uncertainty(v, e)
            @test s isa String
            @test length(s) < 64
        end
        # to_latex(::MinosError) with a non-converged (non-finite) side falls
        # back to the central value — no Inf/NaN leaks into the LaTeX.
        bad = NativeMinuit.MinosError(1, 2.5, Inf, -0.3, false, true,
                                  false, false, false, false, 0)
        ls = to_latex(bad)
        @test !occursin("Inf", ls) && !occursin("NaN", ls)
        @test !occursin("^{+", ls)
        @test occursin("2.5", ls)
        # A well-formed MinosError still renders the asymmetric form.
        good = NativeMinuit.MinosError(1, 2.5, 0.32, -0.28, true, true,
                                   false, false, false, false, 0)
        @test occursin("^{+", to_latex(good))

        # Subnormal / non-finite errors must never throw (was InexactError
        # via round(Int, Inf) when exp10(oerr-2) underflowed).
        for e in (5e-324, 1e-320, floatmin(Float64), Inf, NaN)
            @test _D._format_value_uncertainty(1.0, e) isa String
        end
        @test _D._format_value_minos(1.0, -1e-310, 2e-310; mode = :html) isa String

        # _format_value_minos with one non-finite side degrades to a clean
        # symmetric string (no "inf"/"nan" inside the sup/sub markup).
        h = _D._format_value_minos(8.0, -Inf, 1.1; mode = :html)
        @test !occursin("inf", lowercase(h))
        @test !occursin("<sub>", h)        # degraded, not asymmetric

        # _corr_cell_style must not throw on a non-finite ρ.
        @test _D._corr_cell_style(NaN, false) isa String
        @test _D._corr_cell_style(Inf, false) isa String
    end

    @testset "HTML fit colors are legible" begin
        function relative_luminance(rgb)
            function linear(channel)
                s = channel / 255
                return s <= 0.04045 ? s / 12.92 : ((s + 0.055) / 1.055)^2.4
            end
            r, g, b = linear.(rgb)
            return 0.2126r + 0.7152g + 0.0722b
        end

        function contrast(rgb, fg)
            lo, hi = minmax(relative_luminance(rgb), relative_luminance(fg))
            return (hi + 0.05) / (lo + 0.05)
        end

        function heatmap_contrast(rho)
            style = _D._corr_cell_style(rho, false)
            matched = match(r"background:rgb\((\d+),(\d+),(\d+)\);color:#([0f]{3})$", style)
            rgb = parse.(Int, matched.captures[1:3])
            fg = matched.captures[4] == "000" ? (0, 0, 0) : (255, 255, 255)
            return contrast(rgb, fg)
        end

        @test minimum(heatmap_contrast, range(-1.0, 1.0; length = 511)) ≥ 4.5
        rgb(hex) = [parse(Int, hex[i:i+1]; base = 16) for i in (2, 4, 6)]
        for status in (:ok, :warn, :bad, :unavailable)
            fg, bg = _D._check_colors(status)
            @test contrast(rgb(bg), rgb(fg)) ≥ 4.5
        end
    end

    # ── PDG 950-999 rounding carry ───────────────────────────────────────────
    @testset "PDG 950-999 carry" begin
        # An error mantissa in [0.950, 0.999) rounds UP into the next decade
        # and keeps 2 sig figs (0.96 → "1"), with the value tracking the place.
        @test _D._format_value_uncertainty(5.0, 0.96) == "5 ± 1"
        @test _D._format_value_uncertainty(5.0, 9.7)  == "5 ± 10"
        # A "normal" 2-sig-fig error is unchanged.
        @test _D._format_value_uncertainty(5.0, 0.12) == "5.00 ± 0.12"
    end
end
