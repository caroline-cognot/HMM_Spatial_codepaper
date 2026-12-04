# # Simulations and pooled margins for the figures of the paper
#
#     julia --project=. --threads=auto paper_figures_data.jl    # writes results/simulations.jld2 and results/margins_pooled.jld2
#
# `plots/plots_paper_makie.jl` plots them. A file already saved is skipped.
# - `results/simulations.jld2`: `NSIM` members drawn over 1973-2023 from the model of `fit_real_data.jl`, as
#   `simulation_study.jl` draws a replicate: states `z` (`N × NSIM`), occurrences `Y` and amounts `R`
#   (`D × N × NSIM`). Also the occurrences `Y_K1` of the spatial HMM with one state of `hmm_selection.jl`.
#   Member `i` has seed `i`, whatever the number of threads.
# - `results/margins_pooled.jld2`: the margins fitted with the states pooled, the start of `fit_margins`.
#
# Run it as one job, not as a SLURM array: with `SLURM_ARRAY_TASK_ID` set, `simulation_study.jl` runs a replicate.

include("simulation_study.jl")   # load_truth, simulate, and the settings and functions of fit_real_data.jl

const NSIM = 2                 # simulated members
const SIMULATIONS = joinpath(OUTPUT, "simulations.jld2")
const MARGINS_POOLED = joinpath(OUTPUT, "margins_pooled.jld2")
const HMM_K1 = joinpath(OUTPUT, "hmm_selection", "K1_degree$(DEGREE_HMM).jld2")

"""
    simulate_members(nsim) -> NamedTuple

States `z`, occurrences `Y` and amounts `R` of `nsim` members of the model of `TRUTH`, and occurrences `Y_K1` of the spatial HMM with one state.
"""
function simulate_members(nsim)
    truth = load_truth()
    n2t = dayofyear_Leap.(DATES)
    Y_past = observed_occurrences(ECAD, truth.STAID, first(DATES)-Day(ORDER):Day(1):first(DATES)-Day(1), truth.distances)
    θ = load(HMM_K1, "hmm")
    hmm_K1 = SmoothARPeriodicHMMSpatial([1.0], θ.A, θ.B, θ.R, T, truth.distances; QMC_m=QMC_M)
    D, N = length(truth.STAID), length(n2t)
    z, Y, R, Y_K1 = zeros(Int, N, nsim), zeros(Bool, D, N, nsim), zeros(D, N, nsim), zeros(Bool, D, N, nsim)
    Threads.@threads for i in 1:nsim
        Random.seed!(i)
        start = time()
        member = simulate(truth, n2t, Y_past)
        z[:, i], Y[:, :, i], R[:, :, i] = member.z, member.Y, member.R
        Y_K1[:, :, i] = last(rand(hmm_K1, n2t; Y_past, seq=true))
        println("member $i: $(round((time() - start) / 60, digits=1)) min")
        flush(stdout)
    end
    return (; z, Y, R, Y_K1, dates=collect(DATES), truth.STAID)
end

"""
    fit_pooled_margins(R, n2t) -> NamedTuple

Coefficients `(; p, κ, σ, ξ)` of the margins fitted to the amounts `R` with the states pooled, as `fit_margins` starts.
"""
function fit_pooled_margins(R, n2t)
    D, n = size(R, 1), 2DEGREE_RAIN + 1
    flat(η) = [j == 1 ? η : 0.0 for _ in 1:1, _ in 1:D, j in 1:n]
    return fit_rain_margins(R, ones(Int, size(R, 2)), n2t, (κ=flat(0.0), σ=flat(log(5.0)), ξ=flat(logit(0.8)));
        T, a=WET, b=SMALL, maxiters=5000)
end

if isfile(SIMULATIONS)
    println("The simulations already exist, skipping.")
else
    sims = @time "$NSIM members" simulate_members(NSIM)
    jldsave(SIMULATIONS; sims...)
end

if isfile(MARGINS_POOLED)
    println("The pooled margins already exist, skipping.")
else
    data = load_ecad_rain(ECAD, DATES; order=ORDER)
    margins = @time "pooled margins" fit_pooled_margins(data.R, data.n2t)
    jldsave(MARGINS_POOLED; data.STAID, margins)
end
