# # Simulations and pooled margins for the figures of the paper
#
#     julia --project=. --threads=auto paper_figures_data.jl    # writes the three files below
#
# `plots/plots_paper_makie.jl` plots them. A file already saved is skipped.
# - `results/simulations.jld2`: `NSIM` members drawn over 1973-2023 from the model of `fit_real_data.jl`, as
#   `simulation_study.jl` draws a replicate: states `z` (`N × NSIM`), occurrences `Y` and amounts `R`
#   (`D × N × NSIM`). Member `i` has seed `i`, whatever the number of threads.
# - `results/occurrence_models.jld2`: the models of the occurrences the spatial HMM is compared to in the ROR
#   figures, and `NSIM` members of each over 1973-2023 (`D × N × NSIM`):
#   - `Y_K1`: the spatial HMM with one state of `hmm_selection.jl`;
#   - `Y_ind`: the HMM with independent sites `hmm_ind`, fitted as the start of `fit_occurrences`.
#   Member `i` has seed `NSIM + i`.
# - `results/margins_pooled.jld2`: the margins fitted with the states pooled, the start of `fit_margins`.
#
# Run it as one job, not as a SLURM array: with `SLURM_ARRAY_TASK_ID` set, `simulation_study.jl` runs a replicate.

include("simulation_study.jl")   # load_truth, simulate, and the settings and functions of fit_real_data.jl

const NSIM = 1000               # simulated members
const SIMULATIONS = joinpath(OUTPUT, "simulations.jld2")
const OCCURRENCE_MODELS = joinpath(OUTPUT, "occurrence_models.jld2")
const MARGINS_POOLED = joinpath(OUTPUT, "margins_pooled.jld2")
const HMM_K1 = joinpath(OUTPUT, "hmm_selection", "K1_degree$(DEGREE_HMM).jld2")

"""
    simulate_members(nsim) -> NamedTuple

States `z`, occurrences `Y` and amounts `R` of `nsim` members of the model of `TRUTH`.
"""
function simulate_members(nsim)
    truth = load_truth()
    n2t = dayofyear_Leap.(DATES)
    Y_past = observed_occurrences(ECAD, truth.STAID, first(DATES)-Day(ORDER):Day(1):first(DATES)-Day(1), truth.distances)
    D, N = length(truth.STAID), length(n2t)
    z, Y, R = zeros(Int, N, nsim), zeros(Bool, D, N, nsim), zeros(D, N, nsim)
    Threads.@threads for i in 1:nsim
        Random.seed!(i)
        start = time()
        member = simulate(truth, n2t, Y_past)
        z[:, i], Y[:, :, i], R[:, :, i] = member.z, member.Y, member.R
        println("member $i: $(round((time() - start) / 60, digits=1)) min")
        flush(stdout)
    end
    return (; z, Y, R, dates=collect(DATES), truth.STAID)
end

"""
    fit_occurrence_models(data) -> NamedTuple

The HMM with independent sites `hmm_ind` fitted to the occurrences `data.Y`, and its loglikelihood.
"""
function fit_occurrence_models(data)
    Random.seed!(0)   # the seed of fit_real_data.jl: the same independent HMMs as the start of its spatial fit
    hmm_ind, history = fit_independent(data.Y, data.Y_past, data.n2t)
    return (; hmm_ind, hmm_ind_loglikelihood=loglikelihood(history))
end

"""
    simulate_occurrence_models(nsim, models, data) -> NamedTuple

Occurrences `Y_K1` and `Y_ind` of `nsim` members of the spatial HMM with one state and of `models.hmm_ind`.
"""
function simulate_occurrence_models(nsim, models, data)
    n2t = dayofyear_Leap.(DATES)
    Y_past = observed_occurrences(ECAD, data.STAID, first(DATES)-Day(ORDER):Day(1):first(DATES)-Day(1), data.distances)
    θ = load(HMM_K1, "hmm")
    hmm_K1 = SmoothARPeriodicHMMSpatial([1.0], θ.A, θ.B, θ.R, T, data.distances; QMC_m=QMC_M)
    D, N = length(data.STAID), length(n2t)
    Y_K1, Y_ind = zeros(Bool, D, N, nsim), zeros(Bool, D, N, nsim)
    Threads.@threads for i in 1:nsim
        Random.seed!(nsim + i)
        Y_K1[:, :, i] = last(rand(hmm_K1, n2t; Y_past, seq=true))
        Y_ind[:, :, i] = last(rand(models.hmm_ind, n2t; Y_past, seq=true))
    end
    return (; Y_K1, Y_ind)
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

if isfile(OCCURRENCE_MODELS)
    println("The occurrence models already exist, skipping.")
else
    data = load_ecad_rain(ECAD, DATES; order=ORDER)
    models = fit_occurrence_models(data)
    occurrences = @time "$NSIM members of the occurrence models" simulate_occurrence_models(NSIM, models, data)
    jldsave(OCCURRENCE_MODELS; data.STAID, dates=collect(DATES), occurrences...,
        hmm_ind=(a=copy(ARPeriodicHMM(models.hmm_ind).a), A=copy(parameters(models.hmm_ind).A), B=copy(parameters(models.hmm_ind).B)),
        models.hmm_ind_loglikelihood)
end

if isfile(MARGINS_POOLED)
    println("The pooled margins already exist, skipping.")
else
    data = load_ecad_rain(ECAD, DATES; order=ORDER)
    margins = @time "pooled margins" fit_pooled_margins(data.R, data.n2t)
    jldsave(MARGINS_POOLED; data.STAID, margins)
end
