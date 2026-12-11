# # Shared by the analyses of the bootstrap
#
# Settings, plot functions, the truth `results/real_data_fit.jld2` and the loading of the replicates of
# `simulation_study.jl`, for `bootstrap_analysis.jl` and `comparison_forward_gibbs.jl`. Include it once their
# packages are loaded.
#
# A refit numbers its hidden states as it found them: `load_replicate` matches them to the true states by the
# permutation of its labels that maximizes the days where its Viterbi path ẑ equals the true states z.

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

"""
    replicate_bands(f, replicates) -> NamedTuple

The `bands` of the arrays `f(r)` over the `replicates`.
"""
replicate_bands(f, replicates) = bands(stack(f.(replicates)))

band_at(b, I...) = map(x -> x[I...], b)

"""
    median_with_bands!(ax, x, b, color; minmax = true, linewidth = 2)

Plot the range of `b = bands(…)` if `minmax`, its 95% band in `color` and its median dashed.
"""
function median_with_bands!(ax, x, b, color; minmax=true, linewidth=2)
    minmax && band!(ax, x, b.min, b.max; color=(color, 0.10))
    band!(ax, x, b.lower, b.upper; color=(color, 0.25))
    lines!(ax, x, b.median; color, linewidth, linestyle=:dash)
end

"""
    curve_with_bands!(ax, x, truth, b, color; label = nothing, linewidth = 2)

Plot the range and the 95% band of `b = bands(…)` in `color`, its median dashed and the `truth` solid.
"""
function curve_with_bands!(ax, x, truth, b, color; label=nothing, linewidth=2)
    median_with_bands!(ax, x, b, color; linewidth)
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

D = length(STAID)

stations = read_ecad_stations(joinpath(ECAD, "stations.txt"))

station_name = shortname.(stations.name[indexin(STAID, stations.STAID)])

truth_hmm = periodic_hmm(fitted["hmm"], distances)

K = size(truth_hmm.A, 1)

my_pal = my_palette(K);

truth_margins = margin_curves(fitted["margins"])

truth_field = GneitingMatern(1.0, fitted["covariance"]...)

# ## The replicates

"""
    load_replicate(file; margin_stations = STATIONS_MARGINS) -> NamedTuple or nothing

The refit of `file` with its states matched to the true ones: the curves the figures plot, the margins at
`margin_stations` and the covariance parameters. `nothing` when the file cannot be read, still being written, or
drawn from another truth.
"""
function load_replicate(file; margin_stations=STATIONS_MARGINS)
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
        margins_ẑ=map(m -> m[σ, margin_stations, :], margins_ẑ), margins_z=map(m -> m[:, margin_stations, :], margins_z),
        cov_ẑ=cov_curves(r["covariance_z_hat"]), cov_z=cov_curves(r["covariance_z"]),
        θ_ẑ=r["covariance_z_hat"], θ_z=r["covariance_z"])
end

replicate_number(file) = parse(Int, match(r"^replicate_(\d+)\.jld2$", file)[1])

"""
    load_replicates(folder; numbers = nothing, margin_stations = STATIONS_MARGINS) -> Vector

The replicates of `folder` that `load_replicate` reads, in the order of their numbers, only `numbers` if given.
"""
function load_replicates(folder; numbers=nothing, margin_stations=STATIONS_MARGINS)
    files = filter(f -> occursin(r"^replicate_\d+\.jld2$", f), readdir(folder))
    isnothing(numbers) || filter!(f -> replicate_number(f) in numbers, files)
    sort!(files, by=replicate_number)
    return filter(!isnothing, [load_replicate(joinpath(folder, f); margin_stations) for f in files])
end
