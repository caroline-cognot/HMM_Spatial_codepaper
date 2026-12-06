# # Number of hidden states and degree of the spatial HMM of the occurrences
#
#     julia --project=. --threads=auto hmm_selection.jl                          # every (K, degree), then the table
#     SLURM_ARRAY_TASK_ID=8 julia --project=. --threads=auto hmm_selection.jl    # MODELS[8] only, (K, degree) = (3, 1)
#
# Fits the spatial HMM of the occurrences as `fit_real_data.jl` does, for K = 1, …, 6 hidden states
# and trigonometric degrees 0, 1, 2, and compares the fits by ICL. Each fit is saved to
# `results/hmm_selection/K<K>_degree<degree>.jld2`, and a fit already saved is skipped. Without
# `SLURM_ARRAY_TASK_ID`, the script then writes the criteria of all fits to `results/hmm_selection.csv`.
#
# ICL = log p(Y, ẑ | θ̂) - dof log(N) / 2, as Caroline's (`13PeriodicHMMSpatialBernoulli/test_real_data.jl`),
# so larger is better. ẑ is the Viterbi path, dof counts the coefficients and, unlike Caroline's, the
# K - 1 initial probabilities, and N is the number of days. BIC = -2 log p(Y | θ̂) + dof log N, as
# `bic`: smaller is better.

using Pkg
Pkg.activate(@__DIR__)

using SmoothPeriodicStatsModels
using Optimization, SimpleNonlinearSolve   # load the fitting routines of SmoothPeriodicStatsModels
using OptimizationOptimJL, LineSearches
using Random, Dates
using DelimitedFiles, JLD2

include("ecad_data.jl")

# ## Settings

const ECAD = joinpath(@__DIR__, "..", "..", "00data", "ECA_blended_custom")   # the ECA&D files
const OUTPUT = joinpath(@__DIR__, "results", "hmm_selection")
const TABLE = joinpath(@__DIR__, "results", "hmm_selection.csv")
isdir(OUTPUT) || mkpath(OUTPUT)

const KS = 1:6                           # numbers of hidden states
const DEGREES = 0:2                      # trigonometric degrees of the HMM coefficients
const MODELS = [(K, degree) for K in KS for degree in DEGREES]
# the settings of fit_real_data.jl
const T = 366                            # period, the days of a leap year
const DATES = Date(1973):Day(1):Date(2023, 12, 31)
const ORDER = 1                          # days of local memory
const R0 = 500.0                         # starting spatial range, km
const TDIST = 0.3                        # the range M-step uses pairs closer than TDIST × the largest distance
const QMC_M = 30                         # quasi-Monte-Carlo points per site in the spatial likelihood
const STARTS = 5                         # random starts of the HMM with independent sites
const SPATIAL_STARTS = 1                 # the spatial HMM is fitted from the best SPATIAL_STARTS of them, the best fit kept
const MAXITER_SPATIAL = 20               # EM iterations of the spatial HMM
const SOLVER = LBFGS(linesearch=LineSearches.BackTracking())

"""
    fit_independent(Y, Y_past, n2t, K, degree) -> (hmm, history)

An HMM with `K` states, degree `degree` and independent sites, fitted to the occurrences `Y` from a random start.
"""
function fit_independent(Y, Y_past, n2t, K, degree)
    slices = fit_mle_all_slices(randARPeriodicHMM(K, T, size(Y, 1), ORDER; ξ=[1; zeros(K - 1)], ref_station=1),
        Y, Y_past; n2t, robust=true, rand_ini=true, Dirichlet_α=0.8, n_random_ini=1, Yₜ_extanted=[-12, -7, 0, 6, 13])
    θᴬ, θᴮ = fit_θ!(slices, degree; verbose=false)   # a starting point: no warning when its least squares stop unconverged
    return fit_mle(SmoothARPeriodicHMM(slices.a, θᴬ, θᴮ, T), Y, Y_past;
        n2t, solver=SOLVER, ensemble=EnsembleThreads(), maxiter=10_000, tol=1e-3, robust=true)
end

"""
    fit_occurrences(Y, Y_past, n2t, distances, K, degree) -> (fit, independent)

The spatial HMM with `K` states and degree `degree` as a `SeasonalFit`, and the loglikelihoods of the HMMs with independent sites, best first.

The spatial HMM is fitted from each of the best `SPATIAL_STARTS` of the `STARTS` HMMs with
independent sites, and the fit with the highest loglikelihood is returned.
"""
function fit_occurrences(Y, Y_past, n2t, distances, K, degree)
    starts = K == 1 ? 1 : STARTS   # with one state, every start gives the same fit
    independent = sort([fit_independent(Y, Y_past, n2t, K, degree) for _ in 1:starts];
        by=((_, history),) -> loglikelihood(history), rev=true)
    θᴿ = [j == 1 ? log(R0) : 0.0 for _ in 1:K, j in 1:(2degree+1)]
    spatial = map(first(independent, SPATIAL_STARTS)) do (hmm, _)
        start = SmoothARPeriodicHMMSpatial(fill(1 / K, K), parameters(hmm).A, parameters(hmm).B,
            θᴿ, T, distances; QMC_m=QMC_M)
        fit(SeasonalFit, start, Y, Y_past; n2t, solver=SOLVER, ensemble=EnsembleThreads(),
            maxiter=MAXITER_SPATIAL, tol=1e-3, maxiters_R=100, tdist=TDIST)
    end
    return argmax(loglikelihood, spatial), [loglikelihood(history) for (_, history) in independent]
end

hmm_coefficients(m) = (A=copy(parameters(m).A), B=copy(parameters(m).B), R=copy(parameters(m).R))

fit_file(K, degree) = joinpath(OUTPUT, "K$(K)_degree$(degree).jld2")

"""
    fit_and_save(data, K, degree) -> String

Fit the spatial HMM with `K` states and degree `degree` to `data` and decode its Viterbi path ẑ.
Returns the file its coefficients, ẑ, loglikelihood, complete loglikelihood and `dof` are saved to.
"""
function fit_and_save(data, K, degree)
    (; Y, Y_past, n2t, distances) = data
    Random.seed!(10K + degree)
    f, independent = @time "K = $K, degree = $degree" fit_occurrences(Y, Y_past, n2t, distances, K, degree)
    println("independent HMM loglikelihoods: ", round.(independent; digits=2),
        ", spatial HMM loglikelihood: ", round(loglikelihood(f); digits=2))
    z = viterbi(f.model, Y, Y_past; n2t)
    complete = SmoothPeriodicStatsModels.complete_loglikelihood(f.model, Y, Y_past, z; n2t)
    file = fit_file(K, degree)
    jldsave(file; K, degree, data.STAID, z_hat=z, hmm=hmm_coefficients(f.model),
        hmm_logtots=f.history.logtots, hmm_best_iteration=f.history.best_iteration,
        independent_loglikelihoods=independent, loglikelihood=loglikelihood(f),
        complete_loglikelihood=complete, dof=dof(f), nobs=nobs(f))
    flush(stdout)
    return file
end

const COLUMNS = (:K, :degree, :dof, :loglikelihood, :complete_loglikelihood, :bic, :icl)

"""
    criteria(file) -> NamedTuple

The `COLUMNS` of the fit saved in `file`: BIC, smaller is better, and ICL, larger is better.
"""
function criteria(file)
    K, degree, k, N, ℓ, ℓc = load(file, "K", "degree", "dof", "nobs", "loglikelihood", "complete_loglikelihood")
    return (; K, degree, dof=k, loglikelihood=ℓ, complete_loglikelihood=ℓc,
        bic=-2ℓ + k * log(N), icl=ℓc - k * log(N) / 2)
end

const TASK = get(ENV, "SLURM_ARRAY_TASK_ID", nothing)

todo = TASK === nothing ? MODELS : [MODELS[parse(Int, TASK)]]
to_fit = filter(((K, degree),) -> !isfile(fit_file(K, degree)), todo)
if isempty(to_fit)
    println("Every fit already exists, skipping.")
else
    println("Number of threads: ", Threads.nthreads())
    data = load_ecad_rain(ECAD, DATES; order=ORDER)
    for (K, degree) in to_fit
        fit_and_save(data, K, degree)
    end
end

if TASK === nothing
    rows = [criteria(fit_file(K, degree)) for (K, degree) in MODELS]
    writedlm(TABLE, [permutedims(collect(string.(COLUMNS))); [row[c] for row in rows, c in COLUMNS]], ',')
    icl = Dict((row.K, row.degree) => row.icl for row in rows)
    println("ICL, larger is better")
    println("K \\ degree", join(lpad.(DEGREES, 14)))
    for K in KS
        println(rpad(K, 10), join(lpad.(round.([icl[K, degree] for degree in DEGREES]; digits=1), 14)))
    end
    best = argmax(row -> row.icl, rows)
    println("Largest ICL: K = $(best.K), degree = $(best.degree)")
end
