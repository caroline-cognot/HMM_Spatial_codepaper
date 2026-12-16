# # Block bootstrap over years: the refits against the fit on the data
#
#     julia plots/block_bootstrap_analysis.jl    # writes plots/figures/block_bootstrap_*.pdf
#
# Reads the replicates of `block_bootstrap.jl` present in `results/block_bootstrap/`, each a refit of the rain generator
# on the observed years drawn with replacement, and the fit on the data they are compared to, the model of
# `results/real_data_fit.jld2`. There is no true model: the bands are the sampling variability of the estimates, and
# the solid line is their value on the data. A refit numbers its hidden states as it found them: each is matched to the
# states of the fit on the data by the permutation of its labels that maximizes the days where its Viterbi path ẑ equals
# the Viterbi path of the data fit on the days drawn, `z_ref`. The figures show, per day of the year, the fit on the
# data, the median of the refits, their 2.5-97.5% quantiles and their range:
# - `block_bootstrap_agreement`: the share of days where the matched ẑ equals `z_ref`;
# - `block_bootstrap_Qt`: the transition probabilities Q⁽ᵗ⁾(k, l);
# - `block_bootstrap_RainProba_previousdry`, `block_bootstrap_RainProba_previouswet`: the rain probabilities λ of the six
#   stations of the paper, the previous day dry (h = 0) or wet (h = 1);
# - `block_bootstrap_R`: the spatial scale ρ of the occurrences;
# - `block_bootstrap_margins_Lille_Nice`: the margins given ẑ;
# - `block_bootstrap_covariance`: the covariance C(h, u) of the latent field;
# - `block_bootstrap_covariance_time`: C(0 km, u) against the lag u, with the refits of the parametric bootstrap
#   (`results/bootstrap/`, the same truth, the margins given ẑ) if there are any;
# - `block_bootstrap_covariance_parameters`: the distributions of its parameters, against those of the parametric bootstrap.
# It also prints the agreement of ẑ with z_ref, the covariance at h = 0 km, u = 1 day, and a LaTeX table of the covariance
# parameters. The environment is `plots/`, as for `bootstrap_analysis.jl`; `pdfcrop` must be on the PATH.

using Pkg
Pkg.activate(@__DIR__)

using StochasticWeatherGenerators   # dayofyear_Leap, my_color, shortname
using SmoothPeriodicStatsModels
using Distributions, LogExpFunctions, LinearAlgebra, Dates
using StatsBase
using JLD2
using PrettyTables
using CairoMakie, LaTeXStrings

include("bootstrap_common.jl")   # the settings, the plot functions and the fit on the data

const BLOCK_BOOTSTRAP = joinpath(RESULTS, "block_bootstrap")
const LAGS_TIME = 0:0.1:5        # days, the lags u of C(0, u)

block_band_labels = ["Fit on the data", "Median", "95% CI", "Min/Max"]

# ## The replicates

"""
    load_block_replicate(file) -> NamedTuple or nothing

The refit of `file` with its states matched to those of the fit on the data: the curves the figures plot, the margins at
`STATIONS_MARGINS`, the covariance parameters and the covariance at 0 km against the lag. `nothing` when the file cannot be
read, is still being written, or was made from another fit than `real_data_fit.jld2`.
"""
function load_block_replicate(file)
    r = try
        JLD2.load(file)
    catch e
        println("skipping $(basename(file)): ", sprint(showerror, e))
        return nothing
    end
    if r["original"].covariance != fitted["covariance"] || r["original"].hmm.A != fitted["hmm"].A
        println("skipping $(basename(file)): refits another fit than real_data_fit.jld2")
        return nothing
    end
    σ, agreement = match_states(r["z_ref"], r["z_hat"], K)
    hmm = periodic_hmm(r["hmm"], distances)
    margins = map(m -> m[σ, STATIONS_MARGINS, :], margin_curves(r["margins_z_hat"]))
    θ = r["covariance_z_hat"]
    return (replicate=r["replicate"], σ, agreement, best_iteration=r["hmm_best_iteration"], iterations=length(r["hmm_logtots"]),
        A=hmm.A[σ, σ, :], B=hmm.B[σ, :, STATIONS_PLOT, :], R=hmm.R[σ, :], margins,
        cov=[covariance(GneitingMatern(1.0, θ...), h, u) for h in DISTANCES_COV, u in LAGS_COV],
        cov_time=[covariance(GneitingMatern(1.0, θ...), 0.0, u) for u in LAGS_TIME], θ)
end

files = filter(f -> occursin(r"^replicate_\d+\.jld2$", f), readdir(BLOCK_BOOTSTRAP))
sort!(files, by=replicate_number)
replicates = filter(!isnothing, [load_block_replicate(joinpath(BLOCK_BOOTSTRAP, f)) for f in files])

n_rep = length(replicates)

println("$n_rep replicates")

# The refits of the parametric bootstrap that share the truth of the fit on the data: only their covariance parameters

parametric = if isdir(BOOTSTRAP)
    θs = map(filter(f -> occursin(r"^replicate_\d+\.jld2$", f), readdir(BOOTSTRAP))) do f
        try
            truth, θ = JLD2.load(joinpath(BOOTSTRAP, f), "truth", "covariance_z_hat")
            truth.covariance == fitted["covariance"] ? θ : nothing
        catch
            nothing
        end
    end
    filter(!isnothing, θs)
else
    []
end

println("$(length(parametric)) replicates of the parametric bootstrap")

A_bands, B_bands, R_bands = (replicate_bands(r -> r[x], replicates) for x in (:A, :B, :R))

margins_bands = NamedTuple(par => replicate_bands(r -> r.margins[par], replicates) for par in (:p, :κ, :σ, :ξ))

cov_bands = replicate_bands(r -> r.cov, replicates)

# ## The states

agreement = [r.agreement for r in replicates]

worst = argmin(agreement)

println("share of the days where the matched ẑ equals z_ref: ", summary_interval(agreement),
    ", the lowest ", round(agreement[worst]; sigdigits=3), " (replicate ", replicates[worst].replicate, ")")

println("matching permutations σ (refit state σ[k] is state k of the fit on the data): ", countmap([r.σ for r in replicates]))

println("replicates whose best EM iteration is the last one: ", count(r -> r.best_iteration == r.iterations, replicates), " of $n_rep")

p_agreement = let
    fig = Figure()
    ax = Axis(fig[1, 1], xlabel=L"Share of days where $\hat{z} = z_{ref}$", ylabel="Replicates", width=400, height=250)
    hist!(ax, agreement, bins=30, color=(plots_colors[1], 0.6))
    vlines!(ax, median(agreement), color=:black, linestyle=:dash, linewidth=2)
    resize_to_layout!(fig)
    fig
end

#-
savefigcrop(p_agreement, "block_bootstrap_agreement", FIGURES)

# ## The spatial HMM

p_transition = let
    fig = Figure()
    for k in 1:K
        row, col = fldmod1(k, 2)
        ax = Axis(fig[row, col], limits=(0, 367, 0, 1), yticks=proba_ticks, xticks=(month_days, month_letters), width=310, height=200)
        col > 1 && hideydecorations!(ax, grid=false, ticks=false)
        for l in 1:K
            curve_with_bands!(ax, 1:T, truth_hmm.A[k, l, :], band_at(A_bands, k, l, :), my_pal[l]; label=L"Q^{(t)}(%$k, %$l)")
        end
        hlines!(ax, 0.5, color=:black, linestyle=:dot)
        axislegend(ax, position=:ct, nbanks=K, labelsize=14, patchlabelgap=0, colgap=6, framevisible=false)
    end
    Legend(fig[:, 3], band_elements, block_band_labels)
    resize_to_layout!(fig)
    fig
end

#-
savefigcrop(p_transition, "block_bootstrap_Qt", FIGURES)

#-
function p_rain_proba(h)
    fig = Figure()
    for (idx, s) in enumerate(STATIONS_PLOT)
        row, col = fldmod1(idx, 3)
        ax = Axis(fig[row, col], title=station_name[s], ylabel=(col == 1 ? L"\lambda_{k,s,%$(h - 1)}^{(t)}" : ""), limits=(0, 367, 0, 1),
            yticks=proba_ticks, xticks=(month_days, month_letters), width=212, height=170)
        col > 1 && hideydecorations!(ax, grid=false, ticks=false)
        for k in 1:K
            curve_with_bands!(ax, 1:T, truth_hmm.B[k, :, s, h], band_at(B_bands, k, :, idx, h), my_pal[k])
        end
        hlines!(ax, 0.5, color=:black, linestyle=:dot)
    end
    Legend(fig[:, 4], [band_elements; [LineElement(color=my_pal[k]) for k in 1:K]], [block_band_labels; [L"k = %$k" for k in 1:K]])
    resize_to_layout!(fig)
    return fig
end

#-
savefigcrop(p_rain_proba(1), "block_bootstrap_RainProba_previousdry", FIGURES)
savefigcrop(p_rain_proba(2), "block_bootstrap_RainProba_previouswet", FIGURES)

#-
p_range = let
    fig = Figure()
    ax = Axis(fig[1, 1], ylabel=L"Spatial scale $\rho_{CY,k}^{(t)}$ (km)", xticks=(month_days, month_letters), width=500, height=380)
    for k in 1:K
        curve_with_bands!(ax, 1:T, truth_hmm.R[k, :], band_at(R_bands, k, :), my_pal[k])
    end
    Makie.xlims!(ax, 0, 367)
    Legend(fig[1, 2], [band_elements; [LineElement(color=my_pal[k]) for k in 1:K]], [block_band_labels; [L"k = %$k" for k in 1:K]])
    resize_to_layout!(fig)
    fig
end

#-
savefigcrop(p_range, "block_bootstrap_R", FIGURES)

# ## The margins

p_margins = let
    panels = [(:p, L"p_{k,s}^{(t)}", proba_ticks), (:σ, L"\sigma_{k,s}^{(t)}", Makie.automatic), (:ξ, L"\xi_{k,s}^{(t)}", Makie.automatic),
        (:κ, L"\kappa_{k,s}^{(t)}", Makie.automatic)]
    fig = Figure(fontsize=19) # the largest font for which the month letters fit in panels 185 wide
    for (row, s) in enumerate(STATIONS_MARGINS), (col, (par, ttl, yticks)) in enumerate(panels)
        ax = Axis(fig[row, col], title=(row == 1 ? ttl : ""), titlesize=22, xticks=(month_days, month_letters), yticks=yticks, width=185, height=150)
        for k in 1:K
            curve_with_bands!(ax, 1:T, truth_margins[par][k, s, :], band_at(margins_bands[par], k, row, :), my_pal[k])
        end
        Makie.xlims!(ax, 0, 367)
        par == :p && Makie.ylims!(ax, 0, 1)
        par == :κ && Makie.ylims!(ax, 0, 2)
    end
    for (row, s) in enumerate(STATIONS_MARGINS)
        Label(fig[row, 0], station_name[s], tellheight=false)
    end
    Legend(fig[:, 5], [band_elements; [LineElement(color=my_pal[k]) for k in 1:K]], [block_band_labels; [L"k = %$k" for k in 1:K]])
    resize_to_layout!(fig)
    fig
end

#-
savefigcrop(p_margins, "block_bootstrap_margins_Lille_Nice", FIGURES)

# ## The covariance of the latent field

p_cov = let
    fig = Figure()
    colors = Makie.wong_colors()
    axs = [Axis(fig[row, 1], xlabel=(row == 2 ? "Distance h (km)" : ""), ylabel="Covariance", width=380, height=200) for row in 1:2] # u = 0 above, the lags u > 0 below on their own scale
    for (i, u) in enumerate(LAGS_COV)
        curve_with_bands!(axs[u == 0 ? 1 : 2], DISTANCES_COV, covariance(truth_field, DISTANCES_COV, u), band_at(cov_bands, :, i), colors[i])
    end
    hidexdecorations!(axs[1], grid=false, ticks=false)
    Makie.xlims!.(axs, 0, last(DISTANCES_COV))
    Legend(fig[:, 2], [band_elements; [LineElement(color=colors[i]) for i in eachindex(LAGS_COV)]], [block_band_labels; [L"u = %$u" for u in LAGS_COV]])
    resize_to_layout!(fig)
    fig
end

#-
savefigcrop(p_cov, "block_bootstrap_covariance", FIGURES)

#-
θ_block = Dict(par => [r.θ[par] for r in replicates] for par in COVARIANCE_PARAMETERS)
θ_parametric = Dict(par => [θ[par] for θ in parametric] for par in COVARIANCE_PARAMETERS)

time_curves(θs) = stack([[covariance(GneitingMatern(1.0, θ...), 0.0, u) for u in LAGS_TIME] for θ in θs])

p_cov_time = let
    fig = Figure()
    ax = Axis(fig[1, 1], xlabel="Lag u (days)", ylabel=L"Covariance $C(0\ \mathrm{km}, u)$", width=420, height=280)
    elements, labels = Any[LineElement(color=:black, linewidth=2)], ["Fit on the data"]
    for (color, curves, label) in [(plots_colors[2], isempty(parametric) ? nothing : time_curves(parametric), "Parametric bootstrap"),
        (plots_colors[1], stack(r.cov_time for r in replicates), "Block bootstrap")]
        isnothing(curves) && continue
        b = bands(curves)
        band!(ax, LAGS_TIME, b.lower, b.upper; color=(color, 0.3))
        lines!(ax, LAGS_TIME, b.median; color, linestyle=:dash, linewidth=2)
        push!(elements, [PolyElement(color=(color, 0.3)), LineElement(color=color, linestyle=:dash)])
        push!(labels, label)
    end
    lines!(ax, LAGS_TIME, [covariance(truth_field, 0.0, u) for u in LAGS_TIME]; color=:black, linewidth=2)
    Makie.xlims!(ax, 0, last(LAGS_TIME))
    Legend(fig[1, 2], elements, labels)
    resize_to_layout!(fig)
    fig
end

#-
savefigcrop(p_cov_time, "block_bootstrap_covariance_time", FIGURES)

#-
p_cov_parameters = let
    fig = Figure()
    for (idx, par) in enumerate(COVARIANCE_PARAMETERS)
        row, col = fldmod1(idx, 3)
        ax = Axis(fig[row, col], xlabel=latexstring(PARAMETER_TEX[par], par == :c ? "\\ \\mathrm{(km)}" : par == :a ? "\\ \\mathrm{(days)}" : ""),
            ylabel=(col == 1 ? "Replicates" : ""), width=220, height=150)
        edges = range(extrema([θ_block[par]; θ_parametric[par]; fitted["covariance"][par]])..., length=26)
        isempty(parametric) || hist!(ax, θ_parametric[par], bins=edges, color=(plots_colors[2], 0.5))
        hist!(ax, θ_block[par], bins=edges, color=(plots_colors[1], 0.5))
        vlines!(ax, fitted["covariance"][par], color=:black, linewidth=2)
    end
    Legend(fig[:, 4], [PolyElement(color=(plots_colors[1], 0.5)); isempty(parametric) ? [] : [PolyElement(color=(plots_colors[2], 0.5))];
            LineElement(color=:black)],
        ["Block bootstrap"; isempty(parametric) ? [] : ["Parametric bootstrap"]; "Fit on the data"])
    resize_to_layout!(fig)
    fig
end

#-
savefigcrop(p_cov_parameters, "block_bootstrap_covariance_parameters", FIGURES)

#-
println("covariance at h = 0 km, u = 1 day: fit on the data ", round(covariance(truth_field, 0.0, 1); sigdigits=3),
    ", block bootstrap ", summary_interval([r.cov[1, 2] for r in replicates]),
    isempty(parametric) ? "" : ", parametric bootstrap " * summary_interval([covariance(GneitingMatern(1.0, θ...), 0.0, 1) for θ in parametric]))

for (par, bound) in pairs(COV_UPPER)
    println("replicates within 1% of the upper bound $par = $bound: block ", count(≥(0.99bound), θ_block[par]), " of $n_rep",
        isempty(parametric) ? "" : ", parametric " * string(count(≥(0.99bound), θ_parametric[par]), " of ", length(parametric)))
end

summary_column(θ) = [isempty(θ[par]) ? "" : summary_interval(θ[par]) for par in COVARIANCE_PARAMETERS]

covariance_table = [[round(fitted["covariance"][par]; sigdigits=3) for par in COVARIANCE_PARAMETERS] summary_column(θ_block) summary_column(θ_parametric)]

pretty_table(covariance_table; column_labels=["Fit on the data", "Block bootstrap", "Parametric bootstrap"],
    row_labels=collect(string.(COVARIANCE_PARAMETERS)), stubhead_label="Parameter")

pretty_table(covariance_table; backend=:latex, column_labels=["Fit on the data", "Block bootstrap", "Parametric bootstrap"],
    row_labels=[LatexCell(latexstring(PARAMETER_TEX[par])) for par in COVARIANCE_PARAMETERS],
    stubhead_label="Parameter")
