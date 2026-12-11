# # Parametric bootstrap: forward against Gibbs latent field
#
#     julia plots/comparison_forward_gibbs.jl    # writes plots/figures/comparison_*.pdf
#
# Compares the refits of the replicates whose latent field was drawn forward, `results/bootstrap/`
# (`simulate_latent_field`, the paper's simulator, CHANGES.md 6.2), with those whose field was drawn with Gibbs
# sweeps, `results/bootstrap_gibbs/` (`simulate_latent_field_gibbs`, CHANGES.md 6.3). A replicate number is its
# seed: the two draws of a replicate share their states z and occurrences Y, and differ by the latent field, so by
# the amounts. Only the replicates present in both folders are compared. Bands are the 2.5-97.5% quantiles over the
# replicates, dashed lines their medians.
# - `comparison_covariance`: the covariance C(h, u) against h at u = 0 and 1 day, and against u at h = 0;
# - `comparison_covariance_parameters`: the covariance parameters and C(0 km, 1 day) of each replicate;
# - `comparison_margins_Lille_Nice_z`: the margins of Lille and Nice given z.
# It also prints the agreement of ẑ with z, the errors of the margins over all the stations and a LaTeX table of
# the covariance. The settings, the truth and the loading of the replicates are in `bootstrap_common.jl`.

using Pkg
Pkg.activate(@__DIR__)

using StochasticWeatherGenerators   # dayofyear_Leap, my_color, shortname
using SmoothPeriodicStatsModels
using Distributions, LogExpFunctions, LinearAlgebra, Dates
using StatsBase
using JLD2
using PrettyTables
using CairoMakie, LaTeXStrings

include("bootstrap_common.jl")   # the settings, the truth and load_replicates

const BOOTSTRAP_GIBBS = joinpath(RESULTS, "bootstrap_gibbs")
const LAGS_FINE = 0:0.05:3   # days, the lags u of C(0, u)
const FITS = [(:θ_z, :margins_z, L"Given $z$", "z"), (:θ_ẑ, :margins_ẑ, L"Given $\hat{z}$", "ẑ")]   # covariance, margins, labels

method_names = (forward="Forward", gibbs="Gibbs")

method_colors = (forward=plots_colors[2], gibbs=plots_colors[1])

method_elements = [[PolyElement(color=(method_colors[m], 0.25)), LineElement(color=method_colors[m], linestyle=:dash)] for m in keys(method_names)]

# ## The replicates

gibbs = load_replicates(BOOTSTRAP_GIBBS; margin_stations=1:D)

forward = load_replicates(BOOTSTRAP; numbers=Set(r.replicate for r in gibbs), margin_stations=1:D)

common = intersect([r.replicate for r in forward], [r.replicate for r in gibbs])

runs = (forward=filter(r -> r.replicate in common, forward), gibbs=filter(r -> r.replicate in common, gibbs))

n_rep = length(common)

println("$n_rep replicates in both folders")

true_states(folder, n) = jldopen(f -> f["z"], joinpath(folder, "replicate_$n.jld2"))

println("same true states z in the two draws of every replicate: ", all(n -> true_states(BOOTSTRAP, n) == true_states(BOOTSTRAP_GIBBS, n), common))

for m in keys(runs)
    println(method_names[m], ": share of the days where the matched ẑ equals z ", summary_interval([r.agreement for r in runs[m]]))
end

# ## The covariance of the latent field

"""
    covariance_panels(θ) -> NamedTuple

C(h, 0) and C(h, 1) over `DISTANCES_COV`, and C(0, u) over `LAGS_FINE`, with the covariance parameters `θ`.
"""
function covariance_panels(θ)
    m = GneitingMatern(1.0, θ...)
    return (u0=covariance(m, DISTANCES_COV, 0), u1=covariance(m, DISTANCES_COV, 1), h0=[covariance(m, 0.0, u) for u in LAGS_FINE])
end

truth_panels = covariance_panels(fitted["covariance"])

panel_bands = Dict((m, fit) => NamedTuple(p => replicate_bands(r -> covariance_panels(r[fit])[p], runs[m]) for p in keys(truth_panels))
                   for m in keys(runs), (fit, _) in FITS)

p_cov = let
    fig = Figure()
    columns = [(:u0, DISTANCES_COV, L"$u = 0$ day", "Distance h (km)"), (:u1, DISTANCES_COV, L"$u = 1$ day", "Distance h (km)"),
        (:h0, LAGS_FINE, L"$h = 0$ km", "Lag u (days)")]
    axs = [Axis(fig[row, col], title=(row == 1 ? ttl : ""), xlabel=(row == 2 ? xlabel : ""), ylabel=(col == 1 ? "Covariance" : ""),
        width=260, height=200) for row in eachindex(FITS), (col, (_, _, ttl, xlabel)) in enumerate(columns)]
    for (row, (fit, _, _, _)) in enumerate(FITS), (col, (p, x, _, _)) in enumerate(columns)
        for m in keys(runs)
            median_with_bands!(axs[row, col], x, panel_bands[(m, fit)][p], method_colors[m]; minmax=false)
        end
        lines!(axs[row, col], x, truth_panels[p], color=:black, linewidth=2)
        xlims!(axs[row, col], extrema(x)...)
    end
    for col in eachindex(columns)
        linkyaxes!(axs[:, col]...)
        hidexdecorations!(axs[1, col], grid=false, ticks=false)
    end
    for (row, (_, _, label, _)) in enumerate(FITS)
        Label(fig[row, 0], label, tellheight=false)
    end
    Legend(fig[:, 4], [[LineElement(color=:black)]; method_elements; band_elements[2:3]], ["True"; collect(method_names); band_labels[2:3]])
    resize_to_layout!(fig)
    fig
end

#-
savefigcrop(p_cov, "comparison_covariance", FIGURES)

#-
quantities = [[(par, latexstring(PARAMETER_TEX[par], par == :c ? "\\ \\mathrm{(km)}" : par == :a ? "\\ \\mathrm{(days)}" : ""))
               for par in COVARIANCE_PARAMETERS]; (:C01, L"C(0\ \mathrm{km}, 1\ \mathrm{day})")]

covariance_value(θ, q) = q == :C01 ? covariance(GneitingMatern(1.0, θ...), 0.0, 1) : θ[q]

p_cov_parameters = let
    fig = Figure()
    positions = Dict((:θ_z, :forward) => 1.0, (:θ_z, :gibbs) => 2.0, (:θ_ẑ, :forward) => 3.5, (:θ_ẑ, :gibbs) => 4.5)
    for (idx, (q, label)) in enumerate(quantities)
        row, col = fldmod1(idx, 4)
        ax = Axis(fig[row, col], title=label, xlabel=(row == 2 ? "Given" : ""), xticks=([1.5, 4], [L"$z$", L"$\hat{z}$"]), width=170, height=150)
        for ((fit, m), x) in positions
            boxplot!(ax, fill(x, n_rep), [covariance_value(r[fit], q) for r in runs[m]]; color=(method_colors[m], 0.6), width=0.8)
        end
        hlines!(ax, covariance_value(fitted["covariance"], q), color=:black, linewidth=2)
    end
    Legend(fig[2, 4], [[PolyElement(color=(method_colors[m], 0.6)) for m in keys(method_names)]; LineElement(color=:black)], [collect(method_names); "True"])
    resize_to_layout!(fig)
    fig
end

#-
savefigcrop(p_cov_parameters, "comparison_covariance_parameters", FIGURES)

#-
C01 = Dict((m, fit) => [covariance_value(r[fit], :C01) for r in runs[m]] for m in keys(runs), (fit, _) in FITS)

for (fit, _, _, name) in FITS
    println("C(0 km, 1 day) given $name, true ", round(covariance_value(fitted["covariance"], :C01); sigdigits=3), ": forward ", summary_interval(C01[(:forward, fit)]),
        ", Gibbs ", summary_interval(C01[(:gibbs, fit)]), ", Gibbs above forward in ", count(C01[(:gibbs, fit)] .> C01[(:forward, fit)]), " of $n_rep replicates")
end

columns = [(; m, fit, margins, name) for (fit, margins, _, name) in FITS for m in keys(runs)] # the columns of the tables

column_names = ["$(method_names[c.m]) | $(c.name)" for c in columns]

covariance_table = [[round(covariance_value(fitted["covariance"], q); sigdigits=3) for (q, _) in quantities] [summary_interval([covariance_value(r[c.fit], q) for r in runs[c.m]]) for (q, _) in quantities, c in columns]]

pretty_table(covariance_table; column_labels=["True"; column_names], row_labels=[q == :C01 ? "C(0 km, 1 day)" : string(q) for (q, _) in quantities],
    stubhead_label="Parameter", fit_table_in_display_horizontally=false)

pretty_table(covariance_table; backend=:latex,
    column_labels=["True"; [LatexCell(latexstring("\\text{$(method_names[c.m])} \\mid ", c.fit == :θ_z ? "z" : "\\hat{z}")) for c in columns]],
    row_labels=[LatexCell(label) for (_, label) in quantities], stubhead_label="Parameter")

# ## The margins

"""
    error_cell(c, par) -> String

Median absolute and median signed errors of the curves `par` of the margins in the column `c` of the tables, over the
replicates, states, stations and days, as `absolute (signed)`.
"""
function error_cell(c, par)
    errors = reduce(vcat, [vec(r[c.margins][par] .- truth_margins[par]) for r in runs[c.m]])
    a, b = median(abs.(errors)), median(errors)
    return "$(round(a; sigdigits=2)) ($(b ≥ 0 ? "+" : "")$(round(b; sigdigits=2)))"
end

"""
    degenerate_fits(c; σmax = 100) -> Int

The margins in the column `c` of the tables, one per replicate, state and station, whose scale σ exceeds `σmax` mm on some day.
"""
degenerate_fits(c; σmax=100) = sum(r -> count(>(σmax), maximum(r[c.margins].σ; dims=3)), runs[c.m])

println("errors of the margins over all the stations, median absolute (median signed); the margins with σ above 100 mm on some day")

pretty_table([[error_cell(c, par) for par in (:p, :σ, :ξ, :κ), c in columns]; permutedims(string.(degenerate_fits.(columns)))];
    column_labels=column_names, row_labels=["p", "σ (mm)", "ξ", "κ", "σ > 100 mm"], stubhead_label="Margin", fit_table_in_display_horizontally=false)

p_margins = let
    panels = [(:p, L"p_{k,s}^{(t)}", proba_ticks), (:σ, L"\sigma_{k,s}^{(t)}", Makie.automatic), (:ξ, L"\xi_{k,s}^{(t)}", Makie.automatic),
        (:κ, L"\kappa_{k,s}^{(t)}", Makie.automatic)]
    rows = [(s, m) for s in STATIONS_MARGINS for m in keys(runs)]
    fig = Figure(fontsize=19) # the largest font for which the month letters fit in panels 185 wide
    for (row, (s, m)) in enumerate(rows), (col, (par, ttl, yticks)) in enumerate(panels)
        ax = Axis(fig[row, col], title=(row == 1 ? ttl : ""), titlesize=22, xticks=(month_days, month_letters), yticks=yticks, width=185, height=150)
        b = replicate_bands(r -> r.margins_z[par][:, s, :], runs[m])
        for k in 1:K
            curve_with_bands!(ax, 1:T, truth_margins[par][k, s, :], band_at(b, k, :), my_pal[k])
        end
        xlims!(ax, 0, 367)
        par == :p && ylims!(ax, 0, 1)
    end
    for (row, (s, m)) in enumerate(rows)
        Label(fig[row, 0], "$(station_name[s])\n$(method_names[m])", tellheight=false)
    end
    for (i, s) in enumerate(STATIONS_MARGINS), col in eachindex(panels) # the same y axis for both methods
        linkyaxes!(contents(fig[2i-1, col])[1], contents(fig[2i, col])[1])
    end
    Legend(fig[:, 5], [band_elements; [LineElement(color=my_pal[k]) for k in 1:K]], [band_labels; [L"k = %$k" for k in 1:K]])
    resize_to_layout!(fig)
    fig
end

#-
savefigcrop(p_margins, "comparison_margins_Lille_Nice_z", FIGURES)
