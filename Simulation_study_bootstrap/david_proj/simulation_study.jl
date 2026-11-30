# # Parametric bootstrap of the rain generator, one replicate per run
#
#     SLURM_ARRAY_TASK_ID=17 julia --threads=auto simulation_study.jl    # writes results/replicate_17.jld2
#
# The replicate number, `$SLURM_ARRAY_TASK_ID` on a SLURM array, is the random seed.
#
# A replicate draws hidden states z, occurrences Y, latent field X and amounts R over 1973-2023
# from the model fitted to the ECA&D stations, `TRUTH`, then
# - refits it with `fit_rain_generator`, the procedure of `fit_real_data.jl`: the rain amounts
#   given the estimated states ẑ, saved as `margins_z_hat` and `covariance_z_hat`;
# - refits the rain amounts given the true z and dry probabilities, `margins_z` and `covariance_z`.
# A refit numbers its states as it found them: match them to the true ones through z and ẑ before
# comparing coefficients.
cd(@__DIR__)
using Pkg
Pkg.activate(".")

println("Number of threads: ", Threads.nthreads())
println("Hostname: ", gethostname())
println("CPU: ", Sys.cpu_info()[1].model)
println("Number of CPU cores: ", Sys.CPU_THREADS)

include("fit_real_data.jl")

"""
    load_truth(file = TRUTH) -> NamedTuple

The model saved by `fit_real_data.jl` or `convert_paper_fit.jl`: `distances`, spatial `hmm`, rain `margins` and latent `covariance`.
"""
function load_truth(file=TRUTH)
    distances, hmm, margins, covariance = load(file, "distances", "hmm", "margins", "covariance")
    hmm = SmoothARPeriodicHMMSpatial(fill(1 / K, K), hmm.A, hmm.B, hmm.R, T, distances; QMC_m=QMC_M)
    return (; distances, hmm, margins, covariance=GneitingMatern(1.0, covariance...))
end

"""
    simulate(truth, n2t) -> NamedTuple

States `z`, occurrences `Y` after `Y_past`, latent field `X`, amounts `R` and dry probabilities `pdry` drawn from `truth`.
"""
function simulate(truth, n2t)
    Y_past = rand(Bool, size(truth.distances, 1), ORDER)
    z, Y = rand(truth.hmm, n2t; Y_past, seq=true)
    pdry = dry_probability(ARPeriodicHMMSpatial(truth.hmm), z, Y, Y_past, n2t)
    X = simulate_latent_field_gibbs(truth.covariance, truth.distances, Y, pdry; lag=LAG, sweeps=SWEEPS)
    R = rain_amounts(X, Y, z, n2t, pdry, rain_distributions(truth.margins, T; a=WET, b=SMALL))
    return (; z, Y, Y_past, X, R, pdry)
end

"""
    run_replicate(replicate) -> String

Simulate the data set of seed `replicate`, refit the chain, and return the file the estimates are saved to.
"""
function run_replicate(replicate::Integer)
    file = joinpath(OUTPUT, "replicate_$replicate.jld2")
    if !isfile(file)
        Random.seed!(replicate)
        truth = load_truth()
        n2t = dayofyear_Leap.(DATES)
        (; z, Y, Y_past, R, pdry) = @time "simulation" simulate(truth, n2t)

        fit = fit_rain_generator(Y, Y_past, R, n2t, truth.distances)
        margins_z = @time "margins | z" fit_margins(R, z, n2t)
        covariance_z = @time "covariance | z" fit_latent_covariance(R, Y, z, n2t, pdry, margins_z, truth.distances)
        flush(stdout)

        jldsave(file; replicate, z, z_hat=fit.z,
            hmm=hmm_coefficients(fit.hmm), hmm_logtots=fit.history.logtots, hmm_best_iteration=fit.history.best_iteration,
            margins_z, margins_z_hat=fit.margins,
            covariance_z=covariance_parameters(covariance_z), covariance_z_hat=covariance_parameters(fit.covariance),
            truth=(hmm=hmm_coefficients(truth.hmm), truth.margins, covariance=covariance_parameters(truth.covariance)))
        return file
    else
        println("Replicate $replicate already exists, skipping.")
        flush(stdout)
        return file
    end
end

if haskey(ENV, "SLURM_ARRAY_TASK_ID")
    @time "total" run_replicate(parse(Int, ENV["SLURM_ARRAY_TASK_ID"]))
end
