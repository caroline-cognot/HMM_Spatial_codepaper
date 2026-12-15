# # Temporal dependence of the occurrences: the data against the HMM
#
#     julia --threads=auto plots/occurrence_dependence.jl    # writes plots/figures/occurrence_*.pdf
#
# Tests whether the spatial HMM of the occurrences understates the temporal dependence of the rain occurrences
# (CHANGES.md 6.4): the covariance of the latent field fitted on simulated (z, Y) has a one-day correlation far
# below the true one, while on the observed or true (z, Y) it does not. Statistics of the observed occurrences
# `Y` (1973-2023) are compared with the same statistics of the simulated members of
# - `results/simulations.jld2`: the spatial HMM of `fit_real_data.jl`, the 4 states (band: 2.5-97.5% quantiles over
#   the members, dashed line: median);
# - `results/occurrence_models.jld2`: the spatial HMM with one state (`Y_K1`) and the HMM with independent sites
#   (`Y_ind`), their medians, as references.
# A source whose file is missing is skipped. `MEMBERS=200 julia ...` uses the first 200 members only. The statistics
# of each source are cached in `results/occurrence_dependence/`; delete the file to recompute them.
# - `occurrence_autocorrelation`: autocorrelation of the occurrence of a station at lags 1-10 days, averaged over
#   the stations, and of the number of wet stations per day;
# - `occurrence_autocorrelation_stations`: the same per station, for the six stations of the paper;
# - `occurrence_cross_correlation`: correlation between the occurrences of two stations at lags 0-3 days, against
#   their distance (bins of `BIN` km, the point at 0 km is the autocorrelation);
# - `occurrence_spells`: share of the wet and of the dry spells of at least `l` days, all stations together;
# - `occurrence_interannual`: the variability of the regional wet frequency from year to year and, after removing
#   the mean of the calendar month, from month to month, which an HMM with periodic coefficients does not model.
# It also prints a table of summaries: observed value, simulated median and 2.5-97.5% quantiles, and the share of
# members at or below the observed value (near 0, the model has too little of it; near 1, too much).
# The environment is `plots/`, as for `bootstrap_analysis.jl`; `pdfcrop` must be on the PATH.

using Pkg
Pkg.activate(@__DIR__)

using StochasticWeatherGenerators   # dayofyear_Leap, my_color, shortname
using SmoothPeriodicStatsModels
using Distributions, LogExpFunctions, LinearAlgebra, Dates
using StatsBase, Statistics
using JLD2
using CairoMakie, LaTeXStrings

include("bootstrap_common.jl")   # the settings, the plot functions (savefigcrop, bands) and the colors

BLAS.set_num_threads(1)          # the members are computed in parallel

# ## Settings

const DATES = Date(1973):Day(1):Date(2023, 12, 31)   # the days of fit_real_data.jl
const ORDER = 1                                      # days of Y_past
const SIMULATIONS = joinpath(RESULTS, "simulations.jld2")
const OCCURRENCE_MODELS = joinpath(RESULTS, "occurrence_models.jld2")
const CACHE = joinpath(RESULTS, "occurrence_dependence")
const MEMBERS = parse(Int, get(ENV, "MEMBERS", "1000"))
const LAGMAX = 10                                    # days, the lags of the autocorrelations
const LAGS_CROSS = 0:3                               # days, the lags of the correlations between stations
const SPELL_MAX = 60                                 # days, the longer spells are counted in the last bin
const BIN = 75.0                                     # km, the width of the distance bins

const SOURCES = [
    (key=:hmm, label="Spatial HMM, K = 4", file=SIMULATIONS, name="Y", color=plots_colors[2]),
    (key=:K1, label="Spatial HMM, K = 1", file=OCCURRENCE_MODELS, name="Y_K1", color=plots_colors[3]),
    (key=:ind, label="HMM, independent sites", file=OCCURRENCE_MODELS, name="Y_ind", color=plots_colors[4])]

const YEAR_INDEX = Dates.year.(DATES) .- Dates.year(first(DATES)) .+ 1
const NYEARS = maximum(YEAR_INDEX)
const YEAR_MONTH = (YEAR_INDEX .- 1) .* 12 .+ Dates.month.(DATES)   # 1 to 12 NYEARS

# ## The statistics of one set of occurrences

"""
    spell_counts(Y) -> (wet, dry)

Number of wet and of dry spells of each length 1, …, `SPELL_MAX` (the last holds the longer ones), all the rows of `Y` together.
"""
function spell_counts(Y)
    wet, dry = zeros(Int, SPELL_MAX), zeros(Int, SPELL_MAX)
    for y in eachrow(Y)
        len = 1
        for n in 2:length(y)
            if y[n] == y[n-1]
                len += 1
            else
                (y[n-1] ? wet : dry)[min(len, SPELL_MAX)] += 1
                len = 1
            end
        end
        (y[end] ? wet : dry)[min(len, SPELL_MAX)] += 1
    end
    return wet, dry
end

"""
    group_means(x, index, n) -> Vector

Mean of `x` over the days of each group `1:n`, `index` giving the group of each day.
"""
function group_means(x, index, n)
    s, c = zeros(n), zeros(n)
    for (xᵢ, i) in zip(x, index)
        s[i] += xᵢ
        c[i] += 1
    end
    return s ./ c
end

"""
    dependence_statistics(Y) -> NamedTuple

Statistics of the `D × N` occurrences `Y`, the days being those of `DATES`:
- `cross[s, t, j]`: correlation of the occurrence at station `s` on day `n` with that at `t` on day `n + u`, `u = LAGS_CROSS[j]`;
- `autocorr[u, s]`: autocorrelation of station `s` at lag `u = 1, …, LAGMAX`;
- `count_acf[u]`: autocorrelation of the number of wet stations;
- `wet`, `dry`: the numbers of spells of each length;
- `yearly`: standard deviation over the years of the share of wet stations and days of the year;
- `monthly`: the same over the months, after removing the mean of each calendar month.
"""
function dependence_statistics(Y::AbstractMatrix{Bool})
    D, N = size(Y)
    X = Float64.(Y)
    sd = vec(std(X; dims=2, corrected=false))
    Xc = X .- mean(X; dims=2)
    cross = zeros(D, D, length(LAGS_CROSS))
    for (j, u) in enumerate(LAGS_CROSS)
        cross[:, :, j] = (view(Xc, :, 1:N-u) * view(Xc, :, 1+u:N)') ./ ((N - u) .* (sd * sd'))
    end
    autocorr = [dot(view(Xc, s, 1:N-u), view(Xc, s, 1+u:N)) / ((N - u) * sd[s]^2) for u in 1:LAGMAX, s in 1:D]
    count = vec(sum(X; dims=1))
    count_acf = [cor(view(count, 1:N-u), view(count, 1+u:N)) for u in 1:LAGMAX]
    wet, dry = spell_counts(Y)
    share = count ./ D
    monthly = reshape(group_means(share, YEAR_MONTH, 12NYEARS), 12, NYEARS)   # calendar month × year
    return (; cross, autocorr, count_acf, wet, dry, yearly=std(group_means(share, YEAR_INDEX, NYEARS)),
        monthly=std(monthly .- mean(monthly; dims=2)))
end

# ## The observed and the simulated occurrences

data = load_ecad_rain(ECAD, DATES; order=ORDER)
const NSTATIONS = length(data.STAID)
# the simulations cover all the days of DATES, the first of which load_ecad_rain returns as Y_past
const OBSERVED = [data.Y_past data.Y]
size(OBSERVED, 2) == length(DATES) || error("the data have $(size(OBSERVED, 2)) days, DATES $(length(DATES))")
println(NSTATIONS, " stations, ", size(OBSERVED, 2), " days")

obs = dependence_statistics(OBSERVED)

"""
    compute_statistics(source) -> Vector{NamedTuple}

The `dependence_statistics` of the first `MEMBERS` members of `source`, read from its cache or computed.
"""
function compute_statistics(source)
    file = joinpath(CACHE, "$(source.key)_$(MEMBERS).jld2")
    isfile(file) && return load(file, "stats")
    println("reading ", source.name, " of ", basename(source.file))
    flush(stdout)
    Y = load(source.file, source.name)
    size(Y, 1) == NSTATIONS && size(Y, 2) == size(OBSERVED, 2) || error("$(source.name) has the size $(size(Y)), the data ",
        size(OBSERVED))
    jldopen(source.file) do f
        haskey(f, "STAID") && f["STAID"] != data.STAID && error("the stations of $(basename(source.file)) differ from the data's")
    end
    M = min(MEMBERS, size(Y, 3))
    stats = Vector{typeof(obs)}(undef, M)
    @time "$(source.name): $M members" Threads.@threads for i in 1:M
        stats[i] = dependence_statistics(view(Y, :, :, i))
    end
    isdir(CACHE) || mkpath(CACHE)
    jldsave(file; stats)
    return stats
end

sources = filter(s -> isfile(s.file), SOURCES)
length(sources) < length(SOURCES) && println("missing files, skipped: ", [s.name for s in SOURCES if !isfile(s.file)])

sims = Dict(s.key => compute_statistics(s) for s in sources)

# ## Summaries

const OFFDIAGONAL = [CartesianIndex(i, j) for i in 1:NSTATIONS for j in 1:NSTATIONS if i != j]

mean_spell(counts) = sum(eachindex(counts) .* counts) / sum(counts)

const SUMMARIES = [
    ["station autocorrelation, lag $u" => (s -> mean(s.autocorr[u, :])) for u in (1, 2, 3, 5, 10)];
    ["wet stations count autocorrelation, lag $u" => (s -> s.count_acf[u]) for u in (1, 5, 10)];
    ["correlation between stations, lag $u" => (s -> mean(s.cross[I, u+1] for I in OFFDIAGONAL)) for u in LAGS_CROSS];
    "mean wet spell (days, spells capped at $SPELL_MAX)" => (s -> mean_spell(s.wet));
    "mean dry spell (days, spells capped at $SPELL_MAX)" => (s -> mean_spell(s.dry));
    "yearly std of the share of wet stations" => (s -> s.yearly);
    "monthly std of the share of wet stations, month means removed" => (s -> s.monthly)]

println("\nObserved value, then per source the median [2.5%, 97.5%] of the members and the share of members <= observed")
for (label, f) in SUMMARIES
    println(rpad(label, 66), " observed ", round(f(obs); sigdigits=3))
    for s in sources
        v = f.(sims[s.key])
        println("    ", rpad(s.label, 28), round(median(v); sigdigits=3), " [", round(quantile(v, 0.025); sigdigits=3), ", ",
            round(quantile(v, 0.975); sigdigits=3), "]   ", round(mean(v .<= f(obs)); digits=3))
    end
end
println()

# ## Plots

"""
    compare!(ax, x, f)

Draw on `ax` the curve `f(statistics)` against `x` of the observations (black) and of each source: the band and the dashed
median for the spatial HMM with four states, the median for the others.
"""
function compare!(ax, x, f)
    for s in sources
        b = bands(stack(f.(sims[s.key])))
        if s.key == :hmm
            band!(ax, x, b.lower, b.upper; color=(s.color, 0.3))
            lines!(ax, x, b.median; color=s.color, linestyle=:dash, linewidth=2)
        else
            lines!(ax, x, b.median; color=s.color, linewidth=2)
        end
    end
    scatterlines!(ax, x, f(obs); color=:black, linewidth=2, markersize=8)
end

line_legend!(pos) = Legend(pos,
    vcat([[LineElement(color=:black, linewidth=2), MarkerElement(color=:black, marker=:circle, markersize=8)]],
        [s.key == :hmm ? [PolyElement(color=(s.color, 0.3)), LineElement(color=s.color, linestyle=:dash, linewidth=2)] :
         [LineElement(color=s.color, linewidth=2)] for s in sources]),
    ["Data"; [s.label for s in sources]]; orientation=:horizontal, nbanks=2, tellheight=true, tellwidth=false)

lags = 1:LAGMAX

# The autocorrelation of one station and of the number of wet stations

p_autocorrelation = let
    fig = Figure()
    ax1 = Axis(fig[1, 1]; xlabel="Lag (days)", ylabel="Autocorrelation", title="Occurrence of a station, mean", xticks=lags)
    compare!(ax1, lags, s -> vec(mean(s.autocorr; dims=2)))
    ax2 = Axis(fig[1, 2]; xlabel="Lag (days)", title="Number of wet stations", xticks=lags)
    compare!(ax2, lags, s -> s.count_acf)
    line_legend!(fig[2, 1:2])
    fig
end

#-
savefigcrop(p_autocorrelation, "occurrence_autocorrelation", FIGURES)

p_autocorrelation_stations = let
    fig = Figure()
    for (idx, s) in enumerate(STATIONS_PLOT)
        row, col = fldmod1(idx, 3)
        ax = Axis(fig[row, col]; title=data.name[s], xlabel=(row == 2 ? "Lag (days)" : ""),
            ylabel=(col == 1 ? "Autocorrelation" : ""), xticks=[1, 5, 10])
        compare!(ax, lags, st -> st.autocorr[:, s])
    end
    line_legend!(fig[3, 1:3])
    fig
end

#-
savefigcrop(p_autocorrelation_stations, "occurrence_autocorrelation_stations", FIGURES)

# The correlation between two stations against their distance

const EDGES = 0:BIN:(BIN*ceil(maximum(data.distances) / BIN))
const CENTERS = (EDGES[1:end-1] .+ EDGES[2:end]) ./ 2
const BIN_PAIRS = [[I for I in OFFDIAGONAL if EDGES[b] < data.distances[I] <= EDGES[b+1]] for b in 1:length(EDGES)-1]

# the mean correlation at lag index `j` over the pairs of each distance bin; the first value is the mean over the stations
cross_profile(s, j) = [mean(s.cross[i, i, j] for i in 1:NSTATIONS);
                       [isempty(pairs) ? NaN : mean(s.cross[I, j] for I in pairs) for pairs in BIN_PAIRS]]

p_cross = let
    x = [0.0; CENTERS]
    keep = findall(!isnan, cross_profile(obs, 1))
    fig = Figure()
    for (j, u) in enumerate(LAGS_CROSS)
        row, col = fldmod1(j, 2)
        ax = Axis(fig[row, col]; title="Lag $u day" * (u == 1 ? "" : "s"), xlabel=(row == 2 ? "Distance (km)" : ""),
            ylabel=(col == 1 ? "Correlation" : ""))
        compare!(ax, x[keep], s -> cross_profile(s, j)[keep])
    end
    line_legend!(fig[3, 1:2])
    fig
end

#-
savefigcrop(p_cross, "occurrence_cross_correlation", FIGURES)

# The spells

survival(counts) = max.(reverse(cumsum(reverse(counts))) ./ sum(counts), 1e-6)   # share of the spells of at least l days

p_spells = let
    fig = Figure()
    for (col, (title, field)) in enumerate(["Wet spells" => :wet, "Dry spells" => :dry])
        ax = Axis(fig[1, col]; title, xlabel="Length l (days)", ylabel=(col == 1 ? "Share of spells of at least l days" : ""),
            yscale=log10)
        compare!(ax, 1:SPELL_MAX, s -> survival(getproperty(s, field)))
        ylims!(ax, 1e-4, 1)
    end
    line_legend!(fig[2, 1:2])
    fig
end

#-
savefigcrop(p_spells, "occurrence_spells", FIGURES)

# The variability from year to year and from month to month

p_interannual = let
    fig = Figure()
    for (col, (title, field)) in enumerate(["From year to year" => :yearly, "From month to month" => :monthly])
        ax = Axis(fig[1, col]; title, xlabel="Standard deviation of the share of wet stations", ylabel=(col == 1 ? "Density" : ""))
        for s in sources
            hist!(ax, [getproperty(st, field) for st in sims[s.key]]; normalization=:pdf, bins=30, color=(s.color, 0.4))
        end
        vlines!(ax, [getproperty(obs, field)]; color=:black, linewidth=3)
    end
    Legend(fig[2, 1:2], [[LineElement(color=:black, linewidth=3)]; [PolyElement(color=(s.color, 0.4)) for s in sources]],
        ["Data"; [s.label for s in sources]]; orientation=:horizontal, nbanks=2, tellheight=true, tellwidth=false)
    fig
end

#-
savefigcrop(p_interannual, "occurrence_interannual", FIGURES)
