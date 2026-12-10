# # Parametric bootstrap: the refits against the truth
#
#     julia plots/bootstrap_analysis.jl    # writes plots/figures/bootstrap_*.pdf
#
# Reads the replicates of `simulation_study.jl` present in `results/bootstrap/`, while the bootstrap may still run,
# and their truth, the model of `results/real_data_fit.jld2`. A refit numbers its hidden states as it found them:
# each is matched to the true states by the permutation of its labels that maximizes the days where its Viterbi path
# ẑ equals the true states z. The figures show, per day of the year, the true curve, the median of the refits, their
# 2.5-97.5% quantiles and their range, as `Simulation_study_HMMonly/simulation_study.jl` does:
# - `bootstrap_Qt`: the transition probabilities Q⁽ᵗ⁾(k, l);
# - `bootstrap_RainProba_previousdry`, `bootstrap_RainProba_previouswet`: the rain probabilities λ of the six
#   stations of the paper, the previous day dry (h = 0) or wet (h = 1);
# - `bootstrap_R`: the spatial scale ρ of the occurrences;
# - `bootstrap_margins_Lille_Nice_zhat`, `bootstrap_margins_Lille_Nice_z`: the margins given ẑ and given z;
# - `bootstrap_covariance`: the covariance C(h, u) of the latent field given ẑ and given z;
# - `bootstrap_covariance_parameters`: the distributions of its parameters.
# It also prints the agreement of ẑ with z and a LaTeX table of the covariance parameters. The environment is
# `plots/`, as for `plots_paper_makie.jl`; `pdfcrop` must be on the PATH.

using Pkg
Pkg.activate(@__DIR__)

using StochasticWeatherGenerators   # dayofyear_Leap, my_color, shortname
using SmoothPeriodicStatsModels
using Distributions, LogExpFunctions, LinearAlgebra, Dates
using StatsBase
using JLD2
using PrettyTables
using CairoMakie, LaTeXStrings

const PROJECT = dirname(@__DIR__)   # david_proj
include(joinpath(PROJECT, "ecad_data.jl"))        # read_ecad_stations
include(joinpath(PROJECT, "gaussian_field.jl"))   # GneitingMatern, covariance

# ## Settings

const ECAD = joinpath(PROJECT, "..", "..", "00data", "ECA_blended_custom")   # the ECA&D files
const RESULTS = joinpath(PROJECT, "results")
const BOOTSTRAP = joinpath(RESULTS, "bootstrap")
const FIGURES = joinpath(@__DIR__, "figures")
isdir(FIGURES) || mkpath(FIGURES)

const T = 366                                 # period, the days of a leap year
const STATIONS_PLOT = [6, 21, 1, 3, 14, 16]   # the six stations of the paper, in the order of the panels
const STATIONS_MARGINS = [6, 16]              # Lille and Nice, the margins of the paper
const DISTANCES_COV = 0:10:900                # km, distances h of the covariance curves
const LAGS_COV = 0:3                          # days, lags u of the covariance curves
const COVARIANCE_PARAMETERS = (:c, :a, :α, :β, :δ, :ν)
const COV_UPPER = (; α=1.0, δ=10.0)           # the upper bounds of fit_real_data.jl that the refits reach
const PARAMETER_TEX = Dict(:c => "c", :a => "a", :α => "\\alpha", :β => "\\beta", :δ => "\\delta", :ν => "\\nu")

# ## Settings for plotting, as plots_paper_makie.jl

plots_colors = [RGBf(0.0, 0.606, 0.979), RGBf(0.889, 0.436, 0.278), RGBf(0.242, 0.643, 0.304), RGBf(0.764, 0.444, 0.824),
    RGBf(0.676, 0.556, 0.094), RGBf(0.0, 0.666, 0.681), RGBf(0.931, 0.367, 0.576), RGBf(0.777, 0.51, 0.146)] # Plots.jl default colors

set_theme!(theme_latexfonts(); fontsize=18, palette=(color=plots_colors,))

my_palette(K) = plots_colors[my_color.(1:K, K)] # blue for k = 1 (∼wetter) and orange for k = K (∼driest)

month_days = vcat(dayofyear_Leap.(Date.(2000, 1:12)), 366) # x ticks for day of the year plots

month_letters = vcat(string.(first.(monthabbr.(1:12))), "");

proba_ticks = (0:0.25:1, ["0", "0.25", "0.5", "0.75", "1"]) # y ticks of the probability plots

band_elements = [LineElement(color=:black, linestyle=:solid), LineElement(color=:black, linestyle=:dash),
    PolyElement(color=(:black, 0.25)), PolyElement(color=(:black, 0.10))] # legend of curve_with_bands!

band_labels = ["True", "Median", "95% CI", "Min/Max"]

# ## Functions

"""
    savefigcrop(fig, name, path) -> String

Save `fig` as `path/name.pdf` with its white margins cropped by `pdfcrop`.
"""
function savefigcrop(fig, name, path)
    file = joinpath(path, name * ".pdf")
    mktempdir() do dir # cropped outside `path`, then copied once, retrying while Dropbox or a PDF viewer locks the file
        cd(dir) do # on Windows, pdfcrop has permission issues outside of the current folder
            save("figure.pdf", fig)
            run(pipeline(`pdfcrop figure.pdf figure-crop.pdf`, stdout=devnull))
        end
        for attempt in 1:20
            try
                cp(joinpath(dir, "figure-crop.pdf"), file; force=true)
                break
            catch e
                e isa Base.IOError || rethrow()
                attempt == 20 && error("$file stays locked: close it if it is open in a PDF viewer")
                sleep(0.5)
            end
        end
    end
    return file
end

"""
    periodic_hmm(θ, distances) -> ARPeriodicHMMSpatial

The spatial HMM with the coefficients `θ = (; A, B, R)` saved by `fit_real_data.jl` and `simulation_study.jl`.
"""
function periodic_hmm(θ, distances)
    K = size(θ.R, 1)
    return ARPeriodicHMMSpatial(SmoothARPeriodicHMMSpatial(fill(1 / K, K), θ.A, θ.B, θ.R, T, distances))
end

"""
    margin_curves(θ) -> NamedTuple

The `K × D × T` parameters `(; p, κ, σ, ξ)` of the margins with the coefficients `θ`, as `rain_distributions` builds them.
"""
function margin_curves(θ)
    X = design_matrix(TrigBasis(T, size(θ.κ, 3) ÷ 2), 1:T)
    curves(c, link) = [link(dot(view(X, t, :), view(c, k, s, :))) for k in axes(c, 1), s in axes(c, 2), t in 1:T]
    return (p=curves(θ.p, logistic), κ=curves(θ.κ, exp), σ=curves(θ.σ, exp), ξ=curves(θ.ξ, logistic))
end

"""
    permutations_of(n) -> Vector{Vector{Int}}

All the permutations of `1:n`.
"""
permutations_of(n) = n == 1 ? [[1]] : [insert!(copy(p), i, n) for p in permutations_of(n - 1) for i in 1:n]

"""
    match_states(z, ẑ, K) -> (σ, agreement)

The permutation `σ` such that refit state `σ[k]` is true state `k`, maximizing the share `agreement` of days where `σ[ẑ] = z`.
"""
function match_states(z, ẑ, K)
    C = [count(n -> z[n] == k && ẑ[n] == l, eachindex(z)) for k in 1:K, l in 1:K]
    σ = argmax(σ -> sum(C[k, σ[k]] for k in 1:K), permutations_of(K))
    return σ, sum(C[k, σ[k]] for k in 1:K) / length(z)
end

"""
    bands(x) -> NamedTuple

Median, 2.5% and 97.5% quantiles, minimum and maximum of `x` over its last dimension, the replicates.
"""
function bands(x)
    r = ndims(x)
    over_replicates(f) = dropdims(mapslices(f, x; dims=r); dims=r)
    return (median=over_replicates(median), lower=over_replicates(v -> quantile(v, 0.025)),
        upper=over_replicates(v -> quantile(v, 0.975)), min=over_replicates(minimum), max=over_replicates(maximum))
end

band_at(b, I...) = map(x -> x[I...], b)

"""
    curve_with_bands!(ax, x, truth, b, color; label = nothing, linewidth = 2)

Plot the range and the 95% band of `b = bands(…)` in `color`, its median dashed and the `truth` solid.
"""
function curve_with_bands!(ax, x, truth, b, color; label=nothing, linewidth=2)
    band!(ax, x, b.min, b.max; color=(color, 0.10))
    band!(ax, x, b.lower, b.upper; color=(color, 0.25))
    lines!(ax, x, b.median; color, linewidth, linestyle=:dash)
    lines!(ax, x, truth; color, linewidth, label)
end

"""
    summary_interval(x; sigdigits = 3) -> String

The median of `x` and its 2.5-97.5% quantiles, as `median [lower, upper]`.
"""
function summary_interval(x; sigdigits=3)
    m, lo, hi = round.(quantile(x, [0.5, 0.025, 0.975]); sigdigits)
    return "$m [$lo, $hi]"
end

# ## The truth

fitted = JLD2.load(joinpath(RESULTS, "real_data_fit.jld2"))

STAID, distances = fitted["STAID"], fitted["distances"]

stations = read_ecad_stations(joinpath(ECAD, "stations.txt"))

station_name = shortname.(stations.name[indexin(STAID, stations.STAID)])

println("stations of the panels: ", station_name[STATIONS_PLOT])

truth_hmm = periodic_hmm(fitted["hmm"], distances)

K = size(truth_hmm.A, 1)

my_pal = my_palette(K);

truth_margins = margin_curves(fitted["margins"])

truth_field = GneitingMatern(1.0, fitted["covariance"]...)

# ## The replicates

files = filter(f -> occursin(r"^replicate_\d+\.jld2$", f), readdir(BOOTSTRAP))

sort!(files, by=f -> parse(Int, match(r"\d+", f).match))

"""
    load_replicate(file) -> NamedTuple or nothing

The refit of `file` with its states matched to the true ones: the curves the figures plot and the covariance parameters.
`nothing` when the file cannot be read, still being written, or drawn from another truth.
"""
function load_replicate(file)
    r = try
        JLD2.load(file)
    catch e
        println("skipping $(basename(file)): ", sprint(showerror, e))
        return nothing
    end
    if r["truth"].covariance != fitted["covariance"] || r["truth"].hmm.A != fitted["hmm"].A
        println("skipping $(basename(file)): drawn from another truth than real_data_fit.jld2")
        return nothing
    end
    σ, agreement = match_states(r["z"], r["z_hat"], K)
    hmm = periodic_hmm(r["hmm"], distances)
    margins_ẑ, margins_z = margin_curves(r["margins_z_hat"]), margin_curves(r["margins_z"]) # margins_z has the true labels
    cov_curves(θ) = [covariance(GneitingMatern(1.0, θ...), h, u) for h in DISTANCES_COV, u in LAGS_COV]
    return (replicate=r["replicate"], σ, agreement, best_iteration=r["hmm_best_iteration"], iterations=length(r["hmm_logtots"]),
        A=hmm.A[σ, σ, :], B=hmm.B[σ, :, STATIONS_PLOT, :], R=hmm.R[σ, :],
        margins_ẑ=map(m -> m[σ, STATIONS_MARGINS, :], margins_ẑ), margins_z=map(m -> m[:, STATIONS_MARGINS, :], margins_z),
        cov_ẑ=cov_curves(r["covariance_z_hat"]), cov_z=cov_curves(r["covariance_z"]),
        θ_ẑ=r["covariance_z_hat"], θ_z=r["covariance_z"])
end

replicates = filter(!isnothing, [load_replicate(joinpath(BOOTSTRAP, f)) for f in files])

n_rep = length(replicates)

println("$n_rep replicates")

stack_last(f) = stack(f.(replicates)) # the replicates along the last dimension

A_bands, B_bands, R_bands = bands(stack_last(r -> r.A)), bands(stack_last(r -> r.B)), bands(stack_last(r -> r.R))

margins_bands = Dict(fit => NamedTuple(par => bands(stack_last(r -> r[fit][par])) for par in (:p, :κ, :σ, :ξ)) for fit in (:margins_ẑ, :margins_z))

cov_bands = Dict(fit => bands(stack_last(r -> r[fit])) for fit in (:cov_ẑ, :cov_z))

# ## The states

agreement = [r.agreement for r in replicates]

worst = argmin(agreement)

println("share of the days where the matched ẑ equals z: ", summary_interval(agreement),
    ", the lowest ", round(agreement[worst]; sigdigits=3), " (replicate ", replicates[worst].replicate, ")")

println("matching permutations σ (refit state σ[k] is true state k): ", countmap([r.σ for r in replicates]))

println("replicates whose best EM iteration is the last one: ", count(r -> r.best_iteration == r.iterations, replicates), " of $n_rep")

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
    Legend(fig[:, 3], band_elements, band_labels)
    resize_to_layout!(fig)
    fig
end

#-
savefigcrop(p_transition, "bootstrap_Qt", FIGURES)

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
    Legend(fig[:, 4], [band_elements; [LineElement(color=my_pal[k]) for k in 1:K]], [band_labels; [L"k = %$k" for k in 1:K]])
    resize_to_layout!(fig)
    return fig
end

#-
savefigcrop(p_rain_proba(1), "bootstrap_RainProba_previousdry", FIGURES)
savefigcrop(p_rain_proba(2), "bootstrap_RainProba_previouswet", FIGURES)

#-
p_range = let
    fig = Figure()
    ax = Axis(fig[1, 1], ylabel=L"Spatial scale $\rho_{CY,k}^{(t)}$ (km)", xticks=(month_days, month_letters), width=500, height=380)
    for k in 1:K
        curve_with_bands!(ax, 1:T, truth_hmm.R[k, :], band_at(R_bands, k, :), my_pal[k])
    end
    Makie.xlims!(ax, 0, 367)
    Legend(fig[1, 2], [band_elements; [LineElement(color=my_pal[k]) for k in 1:K]], [band_labels; [L"k = %$k" for k in 1:K]])
    resize_to_layout!(fig)
    fig
end

#-
savefigcrop(p_range, "bootstrap_R", FIGURES)

# ## The margins

function p_margins(fit)
    panels = [(:p, L"p_{k,s}^{(t)}", proba_ticks), (:σ, L"\sigma_{k,s}^{(t)}", Makie.automatic), (:ξ, L"\xi_{k,s}^{(t)}", Makie.automatic),
        (:κ, L"\kappa_{k,s}^{(t)}", Makie.automatic)]
    fig = Figure(fontsize=19) # the largest font for which the month letters fit in panels 185 wide
    for (row, s) in enumerate(STATIONS_MARGINS), (col, (par, ttl, yticks)) in enumerate(panels)
        ax = Axis(fig[row, col], title=(row == 1 ? ttl : ""), titlesize=22, xticks=(month_days, month_letters), yticks=yticks, width=185, height=150)
        for k in 1:K
            curve_with_bands!(ax, 1:T, truth_margins[par][k, s, :], band_at(margins_bands[fit][par], k, row, :), my_pal[k])
        end
        Makie.xlims!(ax, 0, 367)
        par == :p && Makie.ylims!(ax, 0, 1)
    end
    for (row, s) in enumerate(STATIONS_MARGINS)
        Label(fig[row, 0], station_name[s], tellheight=false)
    end
    Legend(fig[:, 5], [band_elements; [LineElement(color=my_pal[k]) for k in 1:K]], [band_labels; [L"k = %$k" for k in 1:K]])
    resize_to_layout!(fig)
    return fig
end

#-
savefigcrop(p_margins(:margins_ẑ), "bootstrap_margins_Lille_Nice_zhat", FIGURES)
savefigcrop(p_margins(:margins_z), "bootstrap_margins_Lille_Nice_z", FIGURES)

# ## The covariance of the latent field

p_cov = let
    fig = Figure()
    colors = Makie.wong_colors()
    fits = [(:cov_ẑ, L"Given $\hat{z}$"), (:cov_z, L"Given $z$")]
    axs = [Axis(fig[row, col], title=(row == 1 ? ttl : ""), xlabel=(row == 2 ? "Distance h (km)" : ""), ylabel=(col == 1 ? "Covariance" : ""),
        width=380, height=200) for row in 1:2, (col, (_, ttl)) in enumerate(fits)] # u = 0 above, the lags u > 0 below on their own scale
    for (col, (fit, _)) in enumerate(fits), (i, u) in enumerate(LAGS_COV)
        curve_with_bands!(axs[u == 0 ? 1 : 2, col], DISTANCES_COV, covariance(truth_field, DISTANCES_COV, u), band_at(cov_bands[fit], :, i), colors[i])
    end
    for row in 1:2
        linkyaxes!(axs[row, :]...)
        hideydecorations!(axs[row, 2], grid=false, ticks=false)
    end
    hidexdecorations!.(axs[1, :], grid=false, ticks=false)
    Makie.xlims!.(axs, 0, last(DISTANCES_COV))
    Legend(fig[:, 3], [band_elements; [LineElement(color=colors[i]) for i in eachindex(LAGS_COV)]], [band_labels; [L"u = %$u" for u in LAGS_COV]])
    resize_to_layout!(fig)
    fig
end

#-
savefigcrop(p_cov, "bootstrap_covariance", FIGURES)

#-
θ_ẑ = Dict(par => [r.θ_ẑ[par] for r in replicates] for par in COVARIANCE_PARAMETERS)
θ_z = Dict(par => [r.θ_z[par] for r in replicates] for par in COVARIANCE_PARAMETERS)

p_cov_parameters = let
    fig = Figure()
    for (idx, par) in enumerate(COVARIANCE_PARAMETERS)
        row, col = fldmod1(idx, 3)
        ax = Axis(fig[row, col], xlabel=latexstring(PARAMETER_TEX[par], par == :c ? "\\ \\mathrm{(km)}" : par == :a ? "\\ \\mathrm{(days)}" : ""),
            ylabel=(col == 1 ? "Replicates" : ""), width=220, height=150)
        edges = range(extrema([θ_ẑ[par]; θ_z[par]; fitted["covariance"][par]])..., length=26)
        hist!(ax, θ_ẑ[par], bins=edges, color=(plots_colors[1], 0.5))
        hist!(ax, θ_z[par], bins=edges, color=(plots_colors[2], 0.5))
        vlines!(ax, fitted["covariance"][par], color=:black, linewidth=2)
    end
    Legend(fig[:, 4], [PolyElement(color=(plots_colors[1], 0.5)), PolyElement(color=(plots_colors[2], 0.5)), LineElement(color=:black)],
        [L"Given $\hat{z}$", L"Given $z$", "True"])
    resize_to_layout!(fig)
    fig
end

#-
savefigcrop(p_cov_parameters, "bootstrap_covariance_parameters", FIGURES)

#-
println("covariance at h = 0 km, u = 1 day: true ", round(covariance(truth_field, 0.0, 1); sigdigits=3),
    ", given z ", summary_interval([r.cov_z[1, 2] for r in replicates]), ", given ẑ ", summary_interval([r.cov_ẑ[1, 2] for r in replicates]))

for (par, bound) in pairs(COV_UPPER)
    println("replicates within 1% of the upper bound $par = $bound: given z ", count(≥(0.99bound), θ_z[par]), ", given ẑ ", count(≥(0.99bound), θ_ẑ[par]), " of $n_rep")
end

covariance_table = [[round(fitted["covariance"][par]; sigdigits=3) for par in COVARIANCE_PARAMETERS] [summary_interval(θ_z[par]) for par in COVARIANCE_PARAMETERS] [summary_interval(θ_ẑ[par]) for par in COVARIANCE_PARAMETERS]]

pretty_table(covariance_table; column_labels=["True", "Given z", "Given ẑ"], row_labels=collect(string.(COVARIANCE_PARAMETERS)),
    stubhead_label="Parameter")

pretty_table(covariance_table; backend=:latex, column_labels=["True", LatexCell(L"Given $z$"), LatexCell(L"Given $\hat{z}$")],
    row_labels=[LatexCell(latexstring(PARAMETER_TEX[par])) for par in COVARIANCE_PARAMETERS],
    stubhead_label="Parameter")

# ## Helpers for the bootstrap figures

"""
    lighter(c, f = 0.45) -> RGBf

`c` mixed with a share `f` of white: the secondary color, pink for red and sky blue for blue.
"""
lighter(c, f=0.45) = RGBf(c.r + f * (1 - c.r), c.g + f * (1 - c.g), c.b + f * (1 - c.b))

"""
    ribbons!(ax, x, b, color)

The range and the 95% band of `b = bands(…)` in `color`.
"""
function ribbons!(ax, x, b, color)
    band!(ax, x, b.min, b.max; color=(color, 0.10))
    band!(ax, x, b.lower, b.upper; color=(color, 0.25))
end

"""
    median_and_truth!(ax, x, truth, b, color; label = nothing, linewidth = 2)

The median of `b = bands(…)` dashed and the `truth` solid, in `color`.
"""
function median_and_truth!(ax, x, truth, b, color; label=nothing, linewidth=2)
    lines!(ax, x, b.median; color, linewidth, linestyle=:dash)
    lines!(ax, x, truth; color, linewidth, label)
end

"""
    curve_with_bands!(ax, x, truth, b, color; label = nothing, linewidth = 2)

Plot the range and the 95% band of `b = bands(…)` in `color`, its median dashed and the `truth` solid.
"""
function curve_with_bands!(ax, x, truth, b, color; label=nothing, linewidth=2)
    ribbons!(ax, x, b, color)
    median_and_truth!(ax, x, truth, b, color; label, linewidth)
end

# ## Rain probabilities, previous day dry (h = 0, light color) and wet (h = 1, full color)

p_rain_proba2 = let
    pal_h = (lighter.(my_pal), my_pal) # h = 0 (dry day before) light, h = 1 (wet day before) full
    fig = Figure()
    for (idx, s) in enumerate(STATIONS_PLOT)
        row, col = fldmod1(idx, 3)
        ax = Axis(fig[row, col], title=station_name[s], ylabel=(col == 1 ? L"\lambda_{k,s,h}^{(t)}" : ""), limits=(0, 367, 0, 1),
            yticks=proba_ticks, xticks=(month_days, month_letters), width=240, height=200)
        col > 1 && hideydecorations!(ax, grid=false, ticks=false)
        for h in 1:2, k in 1:K # all the ribbons first, so none hides a curve
            ribbons!(ax, 1:T, band_at(B_bands, k, :, idx, h), pal_h[h][k])
        end
        for h in 1:2, k in 1:K
            median_and_truth!(ax, 1:T, truth_hmm.B[k, :, s, h], band_at(B_bands, k, :, idx, h), pal_h[h][k])
        end
        hlines!(ax, 0.5, color=:black, linestyle=:dot)
    end
    Legend(fig[:, 4],
        [band_elements, [LineElement(color=pal_h[1][k]) for k in 1:K], [LineElement(color=pal_h[2][k]) for k in 1:K]],
        [band_labels, [L"k = %$k" for k in 1:K], [L"k = %$k" for k in 1:K]],
        ["Refits", L"Dry day before ($h = 0$)", L"Wet day before ($h = 1$)"])
    resize_to_layout!(fig)
    fig
end

savefigcrop(p_rain_proba2, "bootstrap_RainProba", FIGURES)

# ## Spatial scale ρ, with the K = 1 fit

p_range2 = let
        hmm_K1 = periodic_hmm(JLD2.load(joinpath(RESULTS, "hmm_selection", "K1_degree1.jld2"), "hmm"), distances)
    fig = Figure()
    ax = Axis(fig[1, 1], ylabel=L"Spatial scale $\rho_{CY,k}^{(t)}$ (km)", xticks=(month_days, month_letters), width=500, height=380)
    for k in 1:K
        ribbons!(ax, 1:T, band_at(R_bands, k, :), my_pal[k])
    end
    for k in 1:K
        median_and_truth!(ax, 1:T, truth_hmm.R[k, :], band_at(R_bands, k, :), my_pal[k])
    end
    lines!(ax, 1:T, hmm_K1.R[1, :], color=:black, linestyle=:dashdot, linewidth=3)
    Makie.xlims!(ax, 0, 367)
    Legend(fig[1, 2], [band_elements; [LineElement(color=my_pal[k]) for k in 1:K]; LineElement(color=:black, linestyle=:dashdot)],
        [band_labels; [L"k = %$k" for k in 1:K]; L"K = 1"])
    resize_to_layout!(fig)
    fig
end

savefigcrop(p_range2, "bootstrap_R", FIGURES)