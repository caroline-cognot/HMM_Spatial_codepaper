# # Figures of the paper
#
#     julia --threads=auto plots/plots_paper_makie.jl    # writes plots/figures/*.pdf
#
# The figures of `41Plots_for_paper/plots_paper_makie.jl` for the fits of `david_proj`, with the plot functions of
# StochasticWeatherGenerators.jl (`errorline!`, `errorlinehist!`, `map_with_stations`, `pmf_spell`, ...) and the
# style of its tutorials. It reads
# - `results/real_data_fit.jld2` (`fit_real_data.jl`): the spatial HMM, its Viterbi path ẑ, the margins and the covariance;
# - `results/hmm_selection/` (`hmm_selection.jl`): the spatial HMMs with K = 1, …, 6 states and degrees 0, 1, 2;
# - `results/simulations.jld2` and `results/margins_pooled.jld2` (`paper_figures_data.jl`): the simulated members
#   and the margins with the states pooled;
# - the ECA&D data, as `fit_real_data.jl` does.
# The environment is `plots/`, apart from the one of the fits: run `Pkg.instantiate()` in it once. `pdfcrop` crops
# the figures and must be on the PATH.
#
# Not plotted, since `david_proj` fits neither: the HMM with independent sites (HMM1_Ind_K4) and the spatial HMM
# without local memory (HMM0_Spa_K4) of the ROR figures.

using Pkg
Pkg.activate(@__DIR__)

using StochasticWeatherGenerators   # errorline!, errorlinehist!, map_with_stations, pmf_spell, longuest_spell, monthly_agg, corTail, vec_triu, my_color, shortname
using SmoothPeriodicStatsModels
import SmoothPeriodicStatsModels as SPSM   # SpatialBernoulli, not exported
using Distributions, LogExpFunctions, LinearAlgebra, Random, Dates
using StatsBase
using JLD2
using PrettyTables
using CairoMakie, LaTeXStrings
using GeoMakie, NaturalEarth   # map_with_stations
using SwarmMakie               # beeswarm

const PROJECT = dirname(@__DIR__)   # david_proj
include(joinpath(PROJECT, "ecad_data.jl"))        # load_ecad_rain
include(joinpath(PROJECT, "rain_margins.jl"))     # EGPD
include(joinpath(PROJECT, "gaussian_field.jl"))   # GneitingMatern, covariance, simulate_latent_field, rain_amounts
include(joinpath(pkgdir(StochasticWeatherGenerators), "examples", "utilities_plot.jl"))   # savefigcrop

# ## Settings

const ECAD = joinpath(PROJECT, "..", "..", "00data", "ECA_blended_custom")   # the ECA&D files
const RESULTS = joinpath(PROJECT, "results")
const FIGURES = joinpath(@__DIR__, "figures")
isdir(FIGURES) || mkpath(FIGURES)

const T = 366                                        # period, the days of a leap year
const DATES = Date(1973):Day(1):Date(2023, 12, 31)   # the days of the data and of the simulations
const KS, DEGREES = 1:6, 0:2                         # the models of hmm_selection.jl
const STATIONS_PLOT = [6, 21, 1, 3, 14, 16]          # the six stations of the paper, in the order of the panels

# ## Settings for plotting

plots_colors = [RGBf(0.0, 0.606, 0.979), RGBf(0.889, 0.436, 0.278), RGBf(0.242, 0.643, 0.304), RGBf(0.764, 0.444, 0.824),
    RGBf(0.676, 0.556, 0.094), RGBf(0.0, 0.666, 0.681), RGBf(0.931, 0.367, 0.576), RGBf(0.777, 0.51, 0.146)] # Plots.jl default colors

set_theme!(theme_latexfonts(); fontsize=16, palette=(color=plots_colors,))

my_palette(K) = plots_colors[my_color.(1:K, K)] # blue for k = 1 (∼wetter) and orange for k = K (∼driest)

month_days = vcat(dayofyear_Leap.(Date.(2000, 1:12)), 366) # x ticks for day of the year plots

month_letters = vcat(string.(first.(monthabbr.(1:12))), "");

legend_simu = ([PolyElement(color=:grey, alpha=0.4), PolyElement(color=:red, alpha=0.5), LineElement(color=:red), LineElement(color=:blue)],
    [L"Simu $q_{0,100}$", L"Simu $q_{25,75}$", L"Simu $q_{50}$", "Obs"]) # legend of the simulation envelopes vs observations

band_legend(color) = [PolyElement(color=(color, 0.18)), PolyElement(color=(color, 0.72), points=Point2f[(0, 1 / 3), (1, 1 / 3), (1, 2 / 3), (0, 2 / 3)]),
    LineElement(color=color)] # legend of the 0-100 and 25-75 envelopes

# ## Functions

"""
    periodic_hmm(θ, distances) -> ARPeriodicHMMSpatial

The spatial HMM with the coefficients `θ = (; A, B, R)` saved by `fit_real_data.jl` and `hmm_selection.jl`.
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
    rolling_sum(r, n) -> Vector

Sum of `r` over each day and its `n - 1` previous days, fewer at the start.
"""
rolling_sum(r, n) = [sum(view(r, max(1, i - n + 1):i)) for i in eachindex(r)]

"""
    exceedance_ratio(R, threshold) -> Vector

Share of the sites where `R` exceeds `threshold`, each day; `threshold` is a number or one value per site.
"""
exceedance_ratio(R, threshold) = vec(mean(R .> threshold, dims=1))

"""
    ratio_pmf(r, days, D) -> Vector

Frequency of each value `0, 1/D, …, 1` of the share of sites `r` on `days`.
"""
ratio_pmf(r, days, D) = counts(round.(Int, D .* r[days]), 0:D) ./ length(days)

"""
    pair_probabilities(Y, days) -> NTuple{4,Matrix}

`ℙ(Yᵢ = 0, Yⱼ = 0)` and `ℙ(Yᵢ = 0, Yⱼ = 1)` on `days`, then the same with `Yⱼ` of the previous day.
"""
function pair_probabilities(Y, days)
    lagged = days[findall(==(1), diff(days)).+1]   # the days whose previous day is in `days`
    dry, wet = 1.0 .- Y[:, days], Float64.(Y[:, days])
    dry_lagged, dry_previous, wet_previous = 1.0 .- Y[:, lagged], 1.0 .- Y[:, lagged.-1], Float64.(Y[:, lagged.-1])
    n, m = length(days), length(lagged)
    return (dry * dry' / n, dry * wet' / n, dry_lagged * dry_previous' / m, dry_lagged * wet_previous' / m)
end

"""
    continuity_ratio(R) -> Matrix

Mean amount of site `k` on the days site `l` is dry over that on the days `l` is wet, when `k` is wet; `NaN` on the diagonal.
"""
function continuity_ratio(R)
    W = Float64.(R .> 0)
    both, n_both = R * W', W * W'   # sums over the days both sites are wet
    alone, n_alone = sum(R, dims=2) .- both, sum(W, dims=2) .- n_both
    CR = @. ifelse((n_alone > 0) & (n_both > 0), (alone / n_alone) / (both / n_both), NaN)
    CR[diagind(CR)] .= NaN
    return CR
end

# ## Data and fits

obs = load_ecad_rain(ECAD, DATES; order=0)   # the amounts R and occurrences Y over DATES

fitted = JLD2.load(joinpath(RESULTS, "real_data_fit.jld2"))

STAID, distances, ẑ, fit_dates = fitted["STAID"], fitted["distances"], fitted["z_hat"], fitted["dates"]

@assert STAID == obs.STAID "the stations of the fit and of the data differ"

D = length(STAID)

station_name = shortname.(obs.name)

println("stations of the panels: ", station_name[STATIONS_PLOT])

hmm = periodic_hmm(fitted["hmm"], distances)

K = size(hmm.A, 1)

degree = (size(fitted["hmm"].R, 2) - 1) ÷ 2

order = Int(log2(size(hmm.B, 4)))

SUFFIX = "_K$(K)_d$(degree)_m$(order)"

my_pal = my_palette(K);

# ## Explanation: the spatial model of the occurrences
#
# Binary fields on a grid of `[0, 2]²` from `SpatialBernoulli`: a site is wet with probability `λ`, with an exponential
# correlation of range `ρ`.

p_brf = let
    Random.seed!(124)
    xg = 0:0.03:2
    locations = [(x, y) for y in xg for x in xg] # x varies fastest
    h = [hypot(a[1] - b[1], a[2] - b[2]) for a in locations, b in locations]
    λs, ρs = [0.2, 0.5], [0.01, 0.1, 0.5]
    fig = Figure()
    for (i, λ) in enumerate(λs), (j, ρ) in enumerate(ρs)
        Y = rand(SPSM.SpatialBernoulli(ρ, fill(λ, length(locations)), h))
        ax = Axis(fig[i, j], limits=(0, 2, 0, 2), width=120, height=120)
        heatmap!(ax, xg, xg, Float64.(reshape(Y, length(xg), length(xg))), colormap=:binary, colorrange=(0, 1))
        i < length(λs) && hidexdecorations!(ax, ticks=false)
        j > 1 && hideydecorations!(ax, ticks=false)
    end
    for (i, λ) in enumerate(λs)
        Label(fig[i, 0], L"\lambda = %$λ", tellheight=false)
    end
    for (j, ρ) in enumerate(ρs)
        Label(fig[0, j], L"\rho = %$ρ", tellwidth=false)
    end
    Legend(fig[1:2, 4], [PolyElement(color=:black), PolyElement(color=:white, strokecolor=:black, strokewidth=1)], [L"Y = 1", L"Y = 0"], framevisible=false)
    resize_to_layout!(fig)
    fig
end

#-
savefigcrop(p_brf, "Lambda_BRF_grid2", FIGURES)

# ## Explanation: the transforms of the EGPD

p_transforms = let
    v = range(0, 1; length=400)
    κ_power, (ξ1, ξ2, w), κ_beta = 2, (0.5, 2, 0.3), 2
    G = [v .^ κ_power, w .* v .^ ξ1 .+ (1 - w) .* v .^ ξ2, cdf.(EGPD(κ_beta, 1.0, 0.5).carrier, v)] # the truncated Beta is the carrier of EGPD
    titles = ["Power", "Mixture power", "Truncated Beta"]
    labels = [L"v^{%$κ_power}", L"$p v^{%$ξ1} + (1-p) v^{%$ξ2}$ ($p=%$w$)", L"G(v;\, \kappa=%$κ_beta)"]
    colors = plots_colors[[1, 3, 4]]
    fig = Figure()
    for i in eachindex(G)
        ax = Axis(fig[1, i], title=titles[i], xlabel=L"v", ylabel=L"G(v)", limits=(0, 1, 0, 1), width=144, height=216)
        i > 1 && hideydecorations!(ax, grid=false, ticks=false)
        lines!(ax, v, v, color=:red, linewidth=1.5, linestyle=:dash)
        lines!(ax, v, G[i], color=colors[i], linewidth=2)
    end
    Legend(fig[1, 4], [LineElement(color=:red, linestyle=:dash); [LineElement(color=c, linewidth=2) for c in colors]], [L"y = v"; labels], framevisible=false)
    resize_to_layout!(fig)
    fig
end

#-
savefigcrop(p_transforms, "Transform_comparison_with_identity", FIGURES)

# ## Explanation: the amounts given the occurrences
#
# On a segment, the occurrence `Y` is a `SpatialBernoulli` of range 0.2, wet with probability 0.7. Given `Y`, the latent
# field `X`, of exponential correlation of range 0.5, is above `Φ⁻¹(ℙ(Y = 0))` exactly at the wet sites
# (`simulate_latent_field`), and the amount is the quantile of an `Exponential(10)` at the level of `X` above that
# threshold (`rain_amounts`).

p_conditional = let
    Random.seed!(123)
    x = 0:0.01:1
    S = length(x)
    h = abs.(x .- x')
    pdry = fill(0.3, S, 1)
    Y = reshape(rand(SPSM.SpatialBernoulli(0.2, 1 .- vec(pdry), h)), S, 1)
    field = GneitingMatern(1.0, 0.5, 1.0, 1.0, 0.0, 0.0, 0.5) # at lag 0, the exponential correlation of range 0.5
    X = simulate_latent_field(field, h, Y, pdry; lag=0)
    R = rain_amounts(X, Y, [1], [1], pdry, fill(Exponential(10), 1, S, 1))
    wet = vec(Y)
    markers = [y ? :circle : :cross for y in wet]
    fig = Figure()
    ax1 = Axis(fig[1, 1], xlabel=L"s", ylabel="Latent Gaussian value", limits=(nothing, nothing, -4.5, 4.5), width=380, height=300)
    hlines!(ax1, quantile(Normal(), pdry[1]), color=:red, label=L"\Phi^{-1}(\mathbb{P}(Y_s = 0))")
    scatter!(ax1, x[.!wet], X[.!wet, 1], color=plots_colors[1], marker=:cross, label=L"X_R(s) \mid Y_s = 0")
    scatter!(ax1, x[wet], X[wet, 1], color=plots_colors[1], marker=:circle, label=L"X_R(s) \mid Y_s = 1")
    axislegend(ax1, position=:rb, framevisible=false)
    ax2 = Axis(fig[1, 2], xlabel=L"s", ylabel="Rain amount (mm)", width=380, height=300)
    scatter!(ax2, x, R[:, 1], color=plots_colors[3], marker=markers, label=L"R_s")
    axislegend(ax2, position=:rt, framevisible=false)
    resize_to_layout!(fig)
    fig
end

#-
savefigcrop(p_conditional, "Example_conditional_generation_dim1", FIGURES)

# ## The stations

selected = [s in STATIONS_PLOT ? 1 : 0 for s in 1:D]

p_map_staid = map_with_stations(obs.LON, obs.LAT, selected; station_name=string.(STAID), precision_scale=50, LON_min=-6, LON_max=10)

#-
savefigcrop(p_map_staid, "map_rien", FIGURES)

p_map = map_with_stations(obs.LON, obs.LAT, selected; precision_scale=50, LON_min=-6, LON_max=10)

#-
savefigcrop(p_map, "map_rien2", FIGURES)

# Table of the stations, in LaTeX

heights = let
    lines = readlines(joinpath(ECAD, "stations.txt"))
    rows = [strip.(split(l, ',')) for l in lines[findfirst(startswith("STAID"), lines)+1:end] if !isempty(strip(l))]
    Dict(parse(Int, r[1]) => parse(Int, r[6]) for r in rows)
end

station_table = hcat(STAID, station_name, round.(obs.LAT, digits=2), round.(obs.LON, digits=2), [heights[id] for id in STAID],
    round.(vec(mean(obs.Y, dims=2)), digits=2), [longuest_spell(y) for y in eachrow(obs.Y)],
    round.(vec(maximum(obs.R, dims=2)), digits=1), round.([mean(filter(>(0), r)) for r in eachrow(obs.R)], digits=2))

pretty_table(station_table; backend=:latex, column_labels=["ID", "Name", "Lat", "Lon", "Elevation (m)", "Rain frequency",
    "Max dry spell duration (days)", "Max daily rainfall", "Mean rainfall"])

# ## Number of hidden states and degree: ICL
filter_deg_0 =true

selection = let
    files = [(K, d, joinpath(RESULTS, "hmm_selection", "K$(K)_degree$(d).jld2")) for K in KS for d in DEGREES]
    missing_fits = [(K, d) for (K, d, file) in files if !isfile(file)]
    isempty(missing_fits) || println("fits missing from results/hmm_selection: ", missing_fits)
    map(filter(f -> isfile(f[3]), files)) do (K, d, file)
        k, N, ℓ, ℓc = JLD2.load(file, "dof", "nobs", "loglikelihood", "complete_loglikelihood")
        (; K, degree=d, bic=-2ℓ + k * log(N), icl=-2ℓc + k * log(N)) # the criteria of hmm_selection.jl: smaller is better
    end
end

if filter_deg_0
    filter!(r -> r.degree != 0, selection)
    println("ICL for degree 0 only")
end
best = argmin(r -> r.icl, selection)

println("Smallest ICL: K = $(best.K), degree = $(best.degree)")

p_icl = let
    markers = [:circle, :utriangle, :diamond]
    degrees = sort(unique(r.degree for r in selection))
    fig = Figure()
    ax = Axis(fig[1, 1], xlabel=L"K", ylabel="ICL", xticks=KS, width=400, height=300)
    beeswarm!(ax, [r.K for r in selection], [r.icl for r in selection]; color=[plots_colors[r.degree+1] for r in selection],
        marker=[markers[r.degree+1] for r in selection], markersize=14)
    Legend(fig[1, 2], [MarkerElement(color=plots_colors[d+1], marker=markers[d+1], markersize=14) for d in degrees],
        [L"\mathrm{deg} = %$d" for d in degrees], framevisible=false)
    resize_to_layout!(fig)
    fig
end

#-
savefigcrop(p_icl, "ICL_m$(order)", FIGURES)

# Table of the ICL, in LaTeX

icl = Dict((r.K, r.degree) => r.icl for r in selection)

pretty_table([round(get(icl, (K, d), NaN), digits=1) for d in DEGREES, K in KS]; backend=:latex,
    column_labels=["K = $K" for K in KS], row_labels=["deg = $d" for d in DEGREES])

# ## Rain in the data

idx_day = [findall(==(t), dayofyear_Leap.(DATES)) for t in 1:T]; # the days of each day of the year

p_raincharac = let
    fig = Figure()
    for (idx, s) in enumerate(STATIONS_PLOT)
        row, col = fldmod1(idx, 3)
        ax = Axis(fig[row, col], title="$(station_name[s]) - $(STAID[s])", ylabel=(col == 1 ? "Rain (mm)" : ""),
            xticks=(month_days, month_letters), limits=(0, 367, 0, 10.5), width=212, height=170)
        ax2 = Axis(fig[row, col], yaxisposition=:right, ylabel=(col == 3 ? L"\mathbb{P}(R > 0)" : ""), limits=(0, 367, 0, 1.05),
            yticklabelcolor=plots_colors[2], ylabelcolor=plots_colors[2], ytickcolor=plots_colors[2])
        hidespines!(ax2)
        hidexdecorations!(ax2)
        linkxaxes!(ax, ax2)
        lines!(ax, 1:T, monthly_agg(obs.R[s, :], idx_day, mean), color=plots_colors[1], linewidth=1.5)
        lines!(ax2, 1:T, monthly_agg(obs.Y[s, :], idx_day, mean), color=plots_colors[2], linewidth=1.5)
    end
    resize_to_layout!(fig)
    fig
end

#-
savefigcrop(p_raincharac, "raincharac", FIGURES)

# ## The spatial HMM
#
# Mean rain probability per hidden state `k`, the previous day dry (`h = 0`) or wet (`h = 1`)

p_map_proba = [map_with_stations(obs.LON, obs.LAT, [[mean(hmm.B[k, :, s, h]) for s in 1:D] for k in 1:K]; colorbar_show=true,
    colorbar_label=L"\overline{\lambda_{k,s,%$(h - 1)}}", precision_scale=50, LON_min=-6, LON_max=10) for h in axes(hmm.B, 4)]

#-
savefigcrop(p_map_proba[1], "RainProbaMap$(SUFFIX)_previousdry", FIGURES)
savefigcrop(p_map_proba[end], "RainProbaMap$(SUFFIX)_previouswet", FIGURES)

#-
p_rain_proba = let
    fig = Figure()
    for (idx, s) in enumerate(STATIONS_PLOT)
        row, col = fldmod1(idx, 3)
        ax = Axis(fig[row, col], title=station_name[s], ylabel=(col == 1 ? L"\lambda_{k,s,h}^{(t)}" : ""), limits=(0, 367, 0, 1),
            yticks=0:0.2:1, xticks=(month_days, month_letters), width=212, height=170)
        col > 1 && hideydecorations!(ax, grid=false, ticks=false)
        for k in 1:K, (h, linestyle) in zip(axes(hmm.B, 4), (:solid, :dash))
            lines!(ax, 1:T, hmm.B[k, :, s, h], color=my_pal[k], linewidth=2.5, linestyle=linestyle)
        end
        hlines!(ax, 0.5, color=:black, linestyle=:dot)
    end
    Legend(fig[:, 4], [LineElement(color=:black, linestyle=:solid); LineElement(color=:black, linestyle=:dash); [LineElement(color=my_pal[k]) for k in 1:K]],
        [L"h = 0"; L"h = 1"; [L"k = %$k" for k in 1:K]], framevisible=false)
    resize_to_layout!(fig)
    fig
end

#-
savefigcrop(p_rain_proba, "RainProba$(SUFFIX)", FIGURES)

#-
p_range = let
    hmm_K1 = periodic_hmm(JLD2.load(joinpath(RESULTS, "hmm_selection", "K1_degree$(degree).jld2"), "hmm"), distances)
    fig = Figure()
    ax = Axis(fig[1, 1], ylabel=L"Spatial scale $\rho_{CY,k}^{(t)}$ (km)", xticks=(month_days, month_letters), limits=(0, 367, nothing, nothing), width=500, height=300)
    for k in 1:K
        lines!(ax, 1:T, hmm.R[k, :], color=my_pal[k], label=L"k = %$k", linewidth=3)
    end
    lines!(ax, 1:T, hmm_K1.R[1, :], color=:black, linestyle=:dash, label=L"K = 1", linewidth=3)
    Legend(fig[1, 2], ax, framevisible=false)
    resize_to_layout!(fig)
    fig
end

#-
savefigcrop(p_range, "R$(SUFFIX)", FIGURES)

#-
p_transition = let
    fig = Figure()
    for k in 1:K
        row, col = fldmod1(k, 2)
        ax = Axis(fig[row, col], limits=(0, 367, 0, 1), xticks=(month_days, month_letters), width=400, height=200)
        col > 1 && hideydecorations!(ax, grid=false, ticks=false)
        for l in 1:K
            lines!(ax, 1:T, hmm.A[k, l, :], color=my_pal[l], linewidth=1.75, label=L"Q_{%$(k)\to %$(l)}")
        end
        hlines!(ax, 0.5, color=:black, linestyle=:dot)
        axislegend(ax, position=:ct, nbanks=K, framevisible=false, colgap=6, patchlabelgap=2)
    end
    resize_to_layout!(fig)
    fig
end

#-
savefigcrop(p_transition, "Qt$(SUFFIX)", FIGURES)

# The Viterbi path ẑ of a few years

p_viterbi = let
    select_years = [2023, 2005, 2003, 1999, 1976]
    z_hat_mat = fill(NaN, T, length(select_years)) # day × year, NaN on the days without a state
    for (i, y) in enumerate(select_years)
        days = findall(d -> year(d) == y, fit_dates)
        z_hat_mat[dayofyear_Leap.(fit_dates[days]), i] = ẑ[days]
    end
    fig = Figure()
    ax = Axis(fig[1, 1], xticks=(month_days, vcat(string.(monthabbr.(1:12)), "")), yticks=(eachindex(select_years), string.(select_years)),
        yreversed=true, xgridvisible=false, ygridvisible=false, width=850, height=60length(select_years))
    heatmap!(ax, 1:T, eachindex(select_years), z_hat_mat, colormap=my_pal, colorrange=(1, K), nan_color=:white)
    hlines!(ax, (1:length(select_years)-1) .+ 0.5, color=:black, linewidth=4)
    xlims!(ax, 0.5, T + 0.5)
    Legend(fig[1, 2], [PolyElement(color=my_pal[k]) for k in 1:K], [L"Z = %$k" for k in 1:K], framevisible=false)
    resize_to_layout!(fig)
    fig
end

#-
savefigcrop(p_viterbi, "Viterbi$(SUFFIX)", FIGURES)

# ## The margins

margins = margin_curves(fitted["margins"])

margins_pooled = let file = joinpath(RESULTS, "margins_pooled.jld2")
    isfile(file) ? margin_curves(JLD2.load(file, "margins")) : nothing # nothing until paper_figures_data.jl has run
end

function p_margins(stations)
    panels = [(:p, L"p_{k,s}^{(t)}"), (:σ, L"\sigma_{k,s}^{(t)}"), (:ξ, L"\xi_{k,s}^{(t)}"), (:κ, L"\kappa_{k,s}^{(t)}")]
    fig = Figure()
    for (row, s) in enumerate(stations), (col, (par, ttl)) in enumerate(panels)
        ax = Axis(fig[row, col], title=(row == 1 ? ttl : ""), xticks=(month_days, month_letters), width=185, height=150)
        par === :p && ylims!(ax, 0, 1)
        row < length(stations) && hidexdecorations!(ax, grid=false, ticks=false)
        isnothing(margins_pooled) || lines!(ax, 1:T, margins_pooled[par][1, s, :], color=:black)
        for k in 1:K
            lines!(ax, 1:T, margins[par][k, s, :], color=my_pal[k])
        end
    end
    for (row, s) in enumerate(stations)
        Label(fig[row, 0], station_name[s], rotation=π / 2, tellheight=false)
    end
    pooled = isnothing(margins_pooled) ? [] : [LineElement(color=:black)]
    Legend(fig[:, 5], [pooled; [LineElement(color=my_pal[k]) for k in 1:K]], [isnothing(margins_pooled) ? [] : [L"K = 1"]; [L"k = %$k" for k in 1:K]], framevisible=false)
    resize_to_layout!(fig)
    return fig
end

p_margins_all = p_margins(STATIONS_PLOT)

#-
savefigcrop(p_margins_all, "4trydeg2sim", FIGURES)

p_margins_lille_nice = p_margins([6, 16])

#-
savefigcrop(p_margins_lille_nice, "4trydeg2sim_Lille_Nice", FIGURES)

p_margins_other = p_margins([21, 1, 3, 14])

#-
savefigcrop(p_margins_other, "4trydeg2sim_other", FIGURES)

# ## The covariance of the latent field

field = GneitingMatern(1.0, fitted["covariance"]...)

p_cov = let
    h = 0:5:900
    fig = Figure()
    ax = Axis(fig[1, 1], xlabel="Distance h (km)", ylabel="Covariance", width=450, height=300)
    for u in 0:3
        lines!(ax, h, covariance(field, h, u), linewidth=2, label=L"u = %$u")
    end
    axislegend(ax, position=:rt, framevisible=false)
    resize_to_layout!(fig)
    fig
end

#-
savefigcrop(p_cov, "covariance_fitted", FIGURES)

# ## Simulations

simulated = JLD2.load(joinpath(RESULTS, "simulations.jld2"))

@assert simulated["STAID"] == STAID && simulated["dates"] == collect(DATES)

Rs, Ys, Ys_K1 = simulated["R"], simulated["Y"], simulated["Y_K1"]; # D × N × Nb

Nb = size(Rs, 3)

years = year.(DATES)

idx_all = [intersect(iy, im) for iy in [findall(==(y), years) for y in unique(years)], im in [findall(==(m), month.(DATES)) for m in 1:12]]; # year × month

seasonname = ["DJF", "MAM", "JJA", "SON"]

idx_seasons = [findall(in(season), month.(DATES)) for season in ([12, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11])];

# ### Dry and wet spells

function p_spells(dw) # dw = 0 for dry spells, 1 for wet spells
    fig = Figure()
    for (idx, s) in enumerate(STATIONS_PLOT)
        row, col = fldmod1(idx, 3)
        ax = Axis(fig[row, col], title=station_name[s], xlabel=(row == 2 ? "Nb of days" : ""), ylabel=(col == 1 ? "PMF" : ""),
            yscale=log10, width=212, height=170)
        all_spells = [pmf_spell(Ys[s, :, i], dw) for i in 1:Nb]
        histo_spell = pmf_spell(obs.Y[s, :], dw)
        spell_range = 1:1:(1+maximum(vcat(reduce(vcat, all_spells), histo_spell)))

        errorlinehist!(ax, all_spells, bins=spell_range, normalization=:probability, errortype=:percentile, percentiles=[0, 100], centertype=:median, color=:red, secondarycolor=:grey, secondaryalpha=0.4)

        errorlinehist!(ax, all_spells, bins=spell_range, normalization=:probability, errortype=:percentile, percentiles=[25, 75], centertype=:median, color=:red, secondaryalpha=0.5)

        errorlinehist!(ax, [histo_spell], bins=spell_range, normalization=:probability, errortype=:percentile, color=:blue, linewidth=1.5, alpha=0.8)
        xlims!(ax, 0, 2 + 1.5maximum(histo_spell))
        ylims!(ax, 1e-4, 1)
        col > 1 && hideydecorations!(ax, grid=false, ticks=false, minorgrid=false, minorticks=false)
    end
    Legend(fig[:, 4], legend_simu..., framevisible=false)
    resize_to_layout!(fig)
    return fig
end

p_spell_dry = p_spells(0)

#-
savefigcrop(p_spell_dry, "dry_spells_few$(SUFFIX)", FIGURES)

p_spell_wet = p_spells(1)

#-
savefigcrop(p_spell_wet, "wet_spells_few$(SUFFIX)", FIGURES)

# ### Quantiles of the cumulated rain

"""
    p_quantiles(aggregate, x, xticks; obs_marker = true) -> Figure

Quantiles 0.9, 0.5 and 0.1 at each `x` of the values `aggregate(r)[x]`, `r` the observed and simulated amounts of the six stations.
"""
function p_quantiles(aggregate, x, xticks; obs_marker=true)
    qs = [0.9, 0.5, 0.1]
    colors = plots_colors[[1, 3, 2]]
    fig = Figure()
    for (idx, s) in enumerate(STATIONS_PLOT)
        row, col = fldmod1(idx, 3)
        ax = Axis(fig[row, col], title=station_name[s], ylabel=(col == 1 ? "Rain (mm)" : ""), xticks=xticks, width=212, height=170)
        members = [aggregate(Rs[s, :, i]) for i in 1:Nb]
        for (q, color) in zip(qs, colors)
            Q = [quantile(v[m], q) for m in eachindex(x), v in members]
            for (α, percentiles) in enumerate(([0, 100], [25, 75]))
                errorline!(ax, x, Q; color, secondaryalpha=0.18α^2, centertype=:median, errortype=:percentile, percentiles)
            end
        end
        observed = aggregate(obs.R[s, :])
        for q in qs
            if obs_marker
                scatterlines!(ax, x, quantile.(observed, q), color=:blue, linewidth=1.75)
            else
                lines!(ax, x, quantile.(observed, q), color=:blue, linewidth=1.75, alpha=0.8)
            end
        end
        xlims!(ax, first(x) - 0.5, last(x) + 0.5)
        ylims!(ax, 0, nothing)
    end
    obs_legend = obs_marker ? [LineElement(color=:blue), MarkerElement(color=:blue, marker=:circle)] : LineElement(color=:blue)
    Legend(fig[:, 4], [band_legend.(colors)..., obs_legend], [L"Simu $q_{90}$", L"Simu $q_{50}$", L"Simu $q_{10}$", "Obs"], framevisible=false)
    resize_to_layout!(fig)
    return fig
end

p_monthly = p_quantiles(r -> [monthly_agg(r, idx_all[:, m]) for m in 1:12], 1:12, (1:12, string.(first.(monthabbr.(1:12)))))

#-
savefigcrop(p_monthly, "SpaTgen_PeriodicEGPDS_deg2", FIGURES)

p_5days = p_quantiles(r -> (c = rolling_sum(r, 5); [c[idx] for idx in idx_day]), 1:T, (month_days, month_letters); obs_marker=false)

#-
savefigcrop(p_5days, "5daycumulSpaTgen_PeriodicEGPDS_deg2", FIGURES)

# ### Autocorrelation of the amounts

p_acf = let
    lags = 0:9
    fig = Figure()
    for (idx, s) in enumerate(STATIONS_PLOT)
        row, col = fldmod1(idx, 3)
        ax = Axis(fig[row, col], title=station_name[s], xlabel=(row == 2 ? "Lag" : ""), ylabel=(col == 1 ? "ACF" : ""), width=212, height=170)
        errorline!(ax, lags, stack(autocor(Rs[s, :, i], lags) for i in 1:Nb), color=plots_colors[2], secondaryalpha=0.4, linewidth=2,
            centertype=:median, errortype=:percentile, percentiles=[0, 100])
        scatterlines!(ax, lags, autocor(obs.R[s, :], lags), color=:blue, linewidth=1.5)
    end
    Legend(fig[:, 4], [[PolyElement(color=(plots_colors[2], 0.4)), LineElement(color=plots_colors[2])], [LineElement(color=:blue), MarkerElement(color=:blue, marker=:circle)]],
        [L"Simu $q_{0,100}$", "Obs"], framevisible=false)
    resize_to_layout!(fig)
    fig
end

#-
savefigcrop(p_acf, "acfrr", FIGURES)

# ### Pairwise probabilities of the occurrences

p_pairwise = let
    titles = [L"\mathbb{P}(Y_{i,n} = 0, Y_{j,n} = 0)", L"\mathbb{P}(Y_{i,n} = 0, Y_{j,n} = 1)",
        L"\mathbb{P}(Y_{i,n} = 0, Y_{j,n-1} = 0)", L"\mathbb{P}(Y_{i,n} = 0, Y_{j,n-1} = 1)"]
    ticks = ([0, 0.5, 1], ["0", "0.5", "1"])
    fig = Figure()
    for (row, days) in enumerate(idx_seasons)
        P_obs = pair_probabilities(obs.Y, days)
        P_members = [pair_probabilities(Ys[:, :, i], days) for i in 1:Nb]
        Label(fig[row, 0], seasonname[row], tellheight=false)
        for col in eachindex(titles)
            ax = Axis(fig[row, col], title=(row == 1 ? titles[col] : ""), xlabel=(row == length(idx_seasons) ? "Observed" : ""),
                ylabel=(col == 1 ? "Simulated" : ""), limits=(0, 1, 0, 1), xticks=ticks, yticks=ticks,
                xminorticks=IntervalsBetween(2), yminorticks=IntervalsBetween(2), xminorgridvisible=true, yminorgridvisible=true, width=165, height=165)
            ablines!(ax, 0, 1, color=:black, linestyle=:dash, linewidth=1)
            scatter!(ax, vec(P_obs[col]), vec(mean(P[col] for P in P_members)), markersize=8, color=plots_colors[1])
            col > 1 && hideydecorations!(ax, grid=false, ticks=false, minorgrid=false, minorticks=false)
            row < length(idx_seasons) && hidexdecorations!(ax, grid=false, ticks=false, minorgrid=false, minorticks=false)
        end
    end
    resize_to_layout!(fig)
    fig
end

#-
savefigcrop(p_pairwise, "probs01", FIGURES)

# ### Correlations, tail dependence and continuity ratio of the amounts

p_cor = let
    q_tail, dmax = 0.95, 800
    cor_obs, cor_sim = vec_triu(cor(obs.R, dims=2)), vec_triu(mean(cor(Rs[:, :, i], dims=2) for i in 1:Nb))
    tail_obs, tail_sim = vec_triu(corTail(obs.R, q_tail; dims=2)), vec_triu(mean(corTail(Rs[:, :, i], q_tail; dims=2) for i in 1:Nb))
    CR_obs, CR_sim = continuity_ratio(obs.R), mean(continuity_ratio(Rs[:, :, i]) for i in 1:Nb)
    near = .!(isnan.(CR_obs) .| isnan.(CR_sim)) .& (distances .< dmax)
    panels = [("Correlations", cor_obs, cor_sim, (-0.1, 1)), (L"Tail index $q = %$q_tail$", tail_obs, tail_sim, (-0.1, 1)),
        ("Continuity ratio, < $dmax km", CR_obs[near], CR_sim[near], (0, 1.5))]
    fig = Figure()
    for (col, (ttl, x, y, lims)) in enumerate(panels)
        ax = Axis(fig[1, col], title=ttl, xlabel="Observations", ylabel=(col == 1 ? "Simulations" : ""), limits=(lims..., lims...),
            xminorticks=IntervalsBetween(2), yminorticks=IntervalsBetween(2), width=225, height=225)
        ablines!(ax, 0, 1, color=:black, linestyle=:dash)
        scatter!(ax, x, y, color=plots_colors[[1, 3, 4][col]])
    end
    resize_to_layout!(fig)
    fig
end

#-
savefigcrop(p_cor, "corplot", FIGURES)

# ### Areal ratios: ROR, QER and ROR above 1 mm

"""
    p_ratio(ratio_obs, ratio_models, xlabel; pmf_max = nothing, xmax = 1, maxlag = 10) -> Figure

Distribution (first row) and autocorrelation (second row) in each season of the daily share of sites `ratio_obs`
and of its simulations `ratio_models = [label => (members, color), ...]`.
"""
function p_ratio(ratio_obs, ratio_models, xlabel; pmf_max=nothing, xmax=1, maxlag=10)
    x, lags = (0:D) ./ D, 0:maxlag
    fig = Figure()
    axs = [Axis(fig[row, m], title=(row == 1 ? seasonname[m] : ""), xlabel=(row == 1 ? xlabel : "Lag"),
        ylabel=(m > 1 ? "" : row == 1 ? "PMF" : "ACF"), width=200, height=150) for row in 1:2, m in eachindex(idx_seasons)]
    for (m, days) in enumerate(idx_seasons)
        for (_, (members, color)) in ratio_models
            errorline!(axs[1, m], x, stack(ratio_pmf(r, days, D) for r in members); color, secondaryalpha=0.2,
                centertype=:median, errortype=:percentile, percentiles=[0, 100])
            errorline!(axs[2, m], lags, stack(autocor(r[days], lags) for r in members); color, secondaryalpha=0.2,
                centertype=:median, errortype=:percentile, percentiles=[0, 100])
        end
        scatter!(axs[1, m], x, ratio_pmf(ratio_obs, days, D), color=:blue, markersize=6)
        scatter!(axs[2, m], lags, autocor(ratio_obs[days], lags), color=:blue, markersize=7)
        limits!(axs[1, m], -0.01, xmax, 0, pmf_max)
    end
    for row in 1:2
        linkyaxes!(axs[row, :]...)
        hideydecorations!.(axs[row, 2:end], grid=false, ticks=false)
    end
    Legend(fig[:, 5], [[[LineElement(color=c), PolyElement(color=(c, 0.2))] for (_, (_, c)) in ratio_models]; MarkerElement(color=:blue, marker=:circle, markersize=8)],
        [first.(ratio_models); "Observations"], framevisible=false)
    resize_to_layout!(fig)
    return fig
end

"""
    p_ratio_spells(ratio_obs, ratio_models, perc; QQ = [5, 95]) -> Figure

Distribution in each season of the length of the spells of days with a share of sites `ratio_obs` at most `perc`, and of
its simulations `ratio_models = [label => (members, color), ...]`.
"""
function p_ratio_spells(ratio_obs, ratio_models, perc; QQ=[5, 95])
    fig = Figure()
    for (m, days) in enumerate(idx_seasons)
        ax = Axis(fig[1, m], title=seasonname[m], xlabel="Nb of days", ylabel=(m == 1 ? "PMF" : ""), yscale=log10, xticks=0:3:15,
            limits=(0.9, 15.5, 9e-4, 1), width=220, height=150)
        spells_obs = pmf_spell(ratio_obs[days] .≤ perc, 1)
        spells = [[pmf_spell(r[days] .≤ perc, 1) for r in members] for (_, (members, _)) in ratio_models]
        bins = 1:(1+maximum(vcat(spells_obs, reduce(vcat, reduce(vcat, spells)))))
        for (spells_model, (_, (_, color))) in zip(spells, ratio_models)
            errorlinehist!(ax, spells_model, bins=bins, normalization=:probability, errortype=:percentile, percentiles=QQ, centertype=:median,
                color=color, secondaryalpha=0.2, alpha=0.6, linewidth=1.5)
        end
        errorlinehist!(ax, [spells_obs], bins=bins, normalization=:probability, errortype=:percentile, color=:blue, linewidth=2)
        m > 1 && hideydecorations!(ax, grid=false, ticks=false, minorgrid=false, minorticks=false)
    end
    Legend(fig[1, 5], [[[LineElement(color=c), PolyElement(color=(c, 0.2))] for (_, (_, c)) in ratio_models]; LineElement(color=:blue)],
        [first.(ratio_models); "Observations"], framevisible=false)
    resize_to_layout!(fig)
    return fig
end

# ROR, the share of wet sites

ROR_obs = exceedance_ratio(obs.Y, 0)

ROR_models = ["HMM1_Spa_K1" => ([exceedance_ratio(view(Ys_K1, :, :, i), 0) for i in 1:Nb], plots_colors[3]),
    "HMM1_Spa_K$K" => ([exceedance_ratio(view(Ys, :, :, i), 0) for i in 1:Nb], plots_colors[2])]

p_ROR = p_ratio(ROR_obs, ROR_models, "ROR"; pmf_max=0.06)

#-
savefigcrop(p_ROR, "RORplots$(SUFFIX)", FIGURES)

p_ROR_spells = [p_ratio_spells(ROR_obs, ROR_models, perc) for perc in (0.1, 0.2)]

#-
savefigcrop(p_ROR_spells[1], "dry_spells_ROR0.1$(SUFFIX)", FIGURES)
savefigcrop(p_ROR_spells[2], "dry_spells_ROR0.2$(SUFFIX)", FIGURES)

# QER, the share of sites above their quantile `q` of the observed amounts

function p_QER(q)
    thresholds = [quantile(r, q) for r in eachrow(obs.R)]
    members = [exceedance_ratio(view(Rs, :, :, i), thresholds) for i in 1:Nb]
    return p_ratio(exceedance_ratio(obs.R, thresholds), ["Simulations" => (members, plots_colors[2])], L"\mathrm{QER}_{%$q}"; pmf_max=0.6, xmax=0.4)
end

p_QER_q95 = p_QER(0.95)

#-
savefigcrop(p_QER_q95, "QER0.95", FIGURES)

for q in [0.75, 0.8, 0.85, 0.9, 0.99]
    savefigcrop(p_QER(q), "QER$q", FIGURES)
end

# ROR above 1 mm

ROR1mm_obs = exceedance_ratio(obs.R, 1.0)

ROR1mm_models = ["HMM1_Spa_K$K" => ([exceedance_ratio(view(Rs, :, :, i), 1.0) for i in 1:Nb], plots_colors[2])]

p_ROR1mm = p_ratio(ROR1mm_obs, ROR1mm_models, L"\mathrm{ROR}_{1.0}"; pmf_max=0.2)

#-
savefigcrop(p_ROR1mm, "RER_1mm", FIGURES)

p_ROR1mm_spells = p_ratio_spells(ROR1mm_obs, ROR1mm_models, 0.1)

#-
savefigcrop(p_ROR1mm_spells, "dry_spells_ROR1mm0.1$(SUFFIX)", FIGURES)
