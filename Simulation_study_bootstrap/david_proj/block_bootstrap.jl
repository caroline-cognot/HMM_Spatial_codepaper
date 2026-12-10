# # Block bootstrap of the rain generator over years, one replicate per run
#
#     SLURM_ARRAY_TASK_ID=17 julia --threads=auto block_bootstrap.jl    # writes results/block_bootstrap/replicate_17.jld2
#
# The replicate number, `$SLURM_ARRAY_TASK_ID` on a SLURM array, is the random seed.
#
# A replicate draws as many years as the observed data holds, with replacement, among the observed years
# (seasonal block bootstrap with blocks of one year, Politis 2001), and concatenates their observed
# occurrences Y and amounts R in the order drawn. Each day keeps its day of the year, so `n2t` follows
# the days drawn. The occurrences before the first day drawn, `Y_past`, are the observed ones before that
# day. It then refits the resampled data with `fit_rain_generator`, exactly as `fit_real_data.jl` fits the
# observed data, small amounts spread included.
# There is no true z: to compare coefficients, match the states of a refit to those of the fit on the
# observed data, `FIT`, through its Viterbi path on the days drawn, `z_ref`, and the refit's ẑ.
# All the indices refer to the days of `load_ecad_rain`, `data.dates`, which may start after `first(DATES)`.
cd(@__DIR__)
using Pkg
Pkg.activate(".")

println("Number of threads: ", Threads.nthreads())
println("Hostname: ", gethostname())
println("CPU: ", Sys.cpu_info()[1].model)
println("Number of CPU cores: ", Sys.CPU_THREADS)

include("fit_real_data.jl")

const FIT = TRUTH   # the fit on the observed data, the reference of the replicates

"""
    resample_years(rng, dates) -> (years, idx)

As many years as `dates` holds, drawn with replacement, and the indices in `dates` of their days, in the order drawn.
"""
function resample_years(rng, dates)
    year_of_day = year.(dates)
    blocks = unique(year_of_day)
    years = rand(rng, blocks, length(blocks))
    idx = reduce(vcat, [findall(==(y), year_of_day) for y in years])
    return years, idx
end

"""
    past_occurrences(Y, Y_past, first_day)

The observed occurrences (`D × ORDER`) of the `ORDER` days before day `first_day` of `Y`, taken from `Y_past` before the first day.
"""
past_occurrences(Y, Y_past, first_day) = hcat(Y_past, Y)[:, first_day:(first_day+ORDER-1)]

"""
    run_replicate(replicate) -> String

Resample the years of seed `replicate`, refit the chain, and return the file the estimates are saved to.
"""
function run_replicate(replicate::Integer)
    dir = joinpath(OUTPUT, "block_bootstrap")
    mkpath(dir)
    file = joinpath(dir, "replicate_$replicate.jld2")
    if !isfile(file)
        Random.seed!(replicate)
        STAID, z_hat, hmm, margins, covariance = load(FIT, "STAID", "z_hat", "hmm", "margins", "covariance")
        data = load_ecad_rain(ECAD, DATES; order=ORDER)
        @assert data.STAID == STAID "the stations of load_ecad_rain differ from those of $FIT"
        @assert size(data.Y, 2) == length(data.dates) == length(z_hat) "the days of load_ecad_rain differ from those of $FIT"

        years, idx = resample_years(Xoshiro(replicate), data.dates)
        Y, R = data.Y[:, idx], data.R[:, idx]
        Y_past = past_occurrences(data.Y, data.Y_past, first(idx))
        n2t = data.n2t[idx]

        fit = @time "fit" fit_rain_generator(Y, Y_past, R, n2t, data.distances;
            R_latent=spread_small_amounts(R; a=WET, b=SMALL))
        flush(stdout)

        jldsave(file; replicate, years, idx, z_ref=z_hat[idx], z_hat=fit.z,
            hmm=hmm_coefficients(fit.hmm), hmm_logtots=fit.history.logtots, hmm_best_iteration=fit.history.best_iteration,
            margins_z_hat=fit.margins, covariance_z_hat=covariance_parameters(fit.covariance),
            original=(; hmm, margins, covariance))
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