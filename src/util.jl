using BenchmarkTools
using Printf
using KernelAbstractions
using JLD2  # WaterLily's save!/load! extension (checkpoints)

iarg(arg) = occursin.(arg, ARGS) |> findfirst
iarg(arg, args) = occursin.(arg, args) |> findfirst
arg_value(arg) = split(ARGS[iarg(arg)], "=")[end]
arg_value(arg, args) = split(args[iarg(arg, args)], "=")[end]
metaparse(x) = eval(Meta.parse(x))
getf(str) = eval(Symbol(replace(str, "-" => "_"))) # case "tgv-periodic" is the function `tgv_periodic`
parsestringlist(x) = filter(!isempty, occursin(',',x) ? split(x,',') : split(x,' '))  .|> x -> filter(x -> !isspace(x), x)

# Developed-flow checkpoints (see develop.jl): one JLD2 file per case, size and float type
checkpoint_name(case, p, ft) = "$(case)_$(p)_$(ft).jld2"
remeasure_case(case) = case in ("cylinder", "cylinder-biotsavart", "jelly-biotsavart")  # moving bodies

# WaterLily.jl#426 moves the time from the `Flow` (the time-step history `flow.Δt`) to the `Simulation` (`sim.clock`),
# and its JLD2 `save!`/`load!` take the `Simulation`. The benchmarks run main and pull requests alike, so they work with both.
clock_in_sim(sim) = hasproperty(sim, :clock) # no WaterLily reference: compare.jl includes this file without loading it
next_Δt(sim) = clock_in_sim(sim) ? sim.clock.Δt : last(sim.flow.Δt)
load_checkpoint!(sim; fname, dir) = clock_in_sim(sim) ? load!(sim; fname, dir) : load!(sim.flow; fname, dir)

# Save a checkpoint that loads on WaterLily before and after WaterLily.jl#426: `load!` reads the time-step history `Δt`
# before it, and the time `t` and step count `it` from it on. Whichever keys `save!` wrote, the others are added. An old
# `load!` drops the last entry of `Δt`, so the history made from `t` and `it` is `it` equal steps and then the next one.
function save_checkpoint!(fname, sim; dir)
    clock_in_sim(sim) ? save!(fname, sim; dir) : save!(fname, sim.flow; dir)
    jldopen(joinpath(dir, fname), "a+") do o
        haskey(o, "t") || (o["t"] = sum(o["Δt"][1:end-1]); o["it"] = length(o["Δt"]) - 1)
        T = eltype(sim.flow.p)
        haskey(o, "Δt") || (o["Δt"] = T[fill(o["t"]/max(o["it"], 1), o["it"]); next_Δt(sim)])
    end
end

# Forward-mode AD runs (benchmark.sh -ft <ftype>+ad<N>): `--partials=[N1,N2,...]` gives the partials of each case (one number:
# of all cases) and the float type of the tags and file names gets the `+ad<N>` suffix, which keeps them apart from the plain
# runs. `--partials=` is matched exactly, since `iarg` also finds the word inside other values.
function partials_arg(args, ncases=1)
    i = findfirst(startswith("--partials="), args)
    isnothing(i) && return fill(0, ncases)
    N = [parse(Int, m.match) for m in eachmatch(r"-?\d+", split(args[i], "="; limit=2)[2])]
    length(N) == 1 && (N = fill(N[1], ncases))
    (length(N) == ncases && all(>=(0), N)) || error("--partials takes the partials of each of the $ncases case(s), 0 or more: got '$(args[i])'")
    return N
end
fp_label(ft, N) = N == 0 ? ft : "$(ft)+ad$(N)"
function split_fp(label)  # "Float32+ad4" -> ("Float32", 4)
    m = match(r"^(.*)\+ad(\d+)$", string(label))
    return isnothing(m) ? (string(label), 0) : (String(m[1]), parse(Int, m[2]))
end
# BiotSavartBCs updates its residual with an atomic `+=` (`_biotBC!`), and atomics do not take Dual numbers
function check_ad_cases(cases, N)
    bad = [c for (c, n) in zip(cases, N) if n > 0 && endswith(c, "-biotsavart")]
    isempty(bad) || error("AD runs do not support the Biot-Savart cases ($(join(bad, ", "))): BiotSavartBCs does not run " *
        "with ForwardDiff.Dual numbers. Give them a plain float type, or pick other cases.")
end

function parse_cla(args; cases=["tgv"], log2p=[(6,7)], max_steps=[100], ftype=[Float32], backend=Array, data_dir="data/")
    cases = !isnothing(iarg("cases", args)) ? arg_value("cases", args) |> metaparse : cases
    log2p = !isnothing(iarg("log2p", args)) ? arg_value("log2p", args) |> metaparse : log2p
    max_steps = !isnothing(iarg("max_steps", args)) ? arg_value("max_steps", args) |> metaparse : max_steps
    ftype = !isnothing(iarg("ftype", args)) ? arg_value("ftype", args) |> metaparse : ftype
    backend = !isnothing(iarg("backend", args)) ? arg_value("backend", args) |> x -> eval(Symbol(x)) : backend
    data_dir = !isnothing(iarg("data_dir", args)) ? arg_value("data_dir", args) : data_dir
    return cases, log2p, max_steps, ftype, backend, data_dir
end

macro add_benchmark(args...)
    ex, b, suite, label = args
    return quote
        $suite[$label] = @benchmarkable begin
            $ex
            KernelAbstractions.synchronize($b)
        end
    end |> esc
end

# Warm up until step count and a wall-clock budget are met and force backend sync
function warmup!(sim, ft, remeasure, KA_backend; min_steps=50, seconds=2.0)
    steps = 0; t0 = time()
    while steps < min_steps || (time() - t0) < seconds
        sim_step!(sim, typemax(ft); max_steps=10, verbose=false, remeasure=remeasure)
        KernelAbstractions.synchronize(KA_backend)
        steps += 10
    end
end

# Reset a sim to its checkpoint (in-place load!) and remeasure the body; no-op for the transient (empty dir)
reset_sim!(sim, fname, dir) = !isempty(dir) && (load_checkpoint!(sim; fname, dir); measure!(sim))

# AD runs: a checkpoint holds no derivatives, so after the warm-up ∂u/∂Re must be non-zero. It may have overflowed: with `quick`
# it grows without bound in sphere and donut (WaterLily.jl#358), and a step costs the same whatever the partials hold.
function check_partials(sim, case, n)
    d = maximum(u -> abs(partials(u, 1)), Array(sim.flow.u))
    println("  log2p = $n: max|∂u/∂Re| = $d after the warm-up", isfinite(d) ? "" : " (overflowed, which does not change the time of a step)")
    d == 0 && error("The AD run of '$case' (log2p=$n) carries no derivative with respect to Re: is `Re` seeded in the case (`seed` in src/cases.jl)?")
end

# Allocations per step averaged over `s` steps: a single step is not representative when the
# number of V-cycles varies from step to step (e.g. jelly-biotsavart). Deterministic, so one pass is enough.
function block_alloc_count(sim, ft, s, remeasure)
    g0 = Base.gc_num()
    for _ in 1:s
        sim_step!(sim, typemax(ft); max_steps=1, remeasure=remeasure)
    end
    Base.gc_alloc_count(Base.GC_Diff(Base.gc_num(), g0)) ÷ s
end

function add_to_suite!(suite, sim_function; case="", p=(3,4,5), s=100, ft=Float32, backend=Array, bstr="CPU", remeasure=false, developed="", resets=nothing, allocs=nothing, npartials=0)
    suite[bstr] = BenchmarkGroup([bstr])
    for n in p
        # A missing checkpoint is an error, raised before the warm-up
        ckpt = isempty(developed) ? "" : joinpath(developed, checkpoint_name(case, n, ft))
        !isempty(ckpt) && !isfile(ckpt) && error("No developed-flow checkpoint at '$ckpt'. Generate it first " *
            "with `julia --project=. develop.jl` (case=$case, log2p=$n), or pass --developed=\"\" to time the startup transient.")
        sim = sim_function(n, backend; T=value_type(ft, npartials))  # `ft` stays the float type of checkpoints and end times
        KA_backend = KernelAbstractions.get_backend(sim.flow.p)
        fname = checkpoint_name(case, n, ft)
        reset_sim!(sim, fname, developed)        # warm up from the developed flow (if any)
        warmup!(sim, ft, remeasure, KA_backend)  # JIT and settle the device clocks
        npartials > 0 && check_partials(sim, case, n)
        isnothing(allocs) || (allocs[repr(n)] = block_alloc_count(sim, ft, s, remeasure))
        isnothing(resets) || push!(resets, (sim=sim, fname=fname, dir=developed))
        suite[bstr][repr(n)] = BenchmarkGroup([repr(n)])
        # one sample = one sim_step! (+ sync), so `run(..., samples=s)` times `s` consecutive steps
        @add_benchmark sim_step!($sim, $typemax($ft); max_steps=1, verbose=false, remeasure=$remeasure) $KA_backend suite[bstr][repr(n)] "sim_step!"
    end
end

waterlily_dir = get(ENV, "WATERLILY_DIR", "")
biotsavart_dir = get(ENV, "BIOTSAVART_DIR", "")  # names the BiotSavartBCs refs of -bs runs in compare.jl
short_hash(dir) = read(`git -C $dir rev-parse --short HEAD`, String) |> x -> strip(x, '\n')
git_hash = short_hash(waterlily_dir)
# Name of the git ref at `hash` in the repository `dir` (or `hash` if none). Refs can share a commit, so the pick
# is fixed: local branches, then tags, then remote branches, never `HEAD`, and master/main win a tie.
function find_git_ref(hash; dir=waterlily_dir)
    refs = [split(r, ' ') for r in split(read(`git -C $dir show-ref -d`, String), '\n') if !isempty(r)]
    for prefix in ("refs/heads/", "refs/tags/", "refs/remotes/")
        names = [split(ref[length(prefix)+1:end], '^')[1] for (h, ref) in refs
                 if startswith(h, hash) && startswith(ref, prefix) && !endswith(ref, "/HEAD")]
        prefix == "refs/remotes/" && (names = [split(n, '/'; limit=2)[end] for n in names]) # drop the remote name
        isempty(names) && continue
        return names[something(findfirst(in(("master", "main")), names), 1)]
    end
    return hash
end
is_git_hash(hash) = find_git_ref(hash) == hash
# A -bs run is tagged `<WaterLily hash>+bs<BiotSavartBCs hash>` (benchmark.jl), any other run `<WaterLily hash>`
split_hash(tag) = (h = split(tag, "+bs"; limit=2); (String(h[1]), length(h) == 2 ? String(h[2]) : nothing))
find_bs_ref(hash) = ispath(joinpath(biotsavart_dir, ".git")) ? find_git_ref(hash; dir=biotsavart_dir) : hash
# WaterLily column of a run: the WaterLily ref, and for a -bs run the BiotSavartBCs ref, e.g. "master (bs main)"
function run_ref(tag)
    wl, bs = split_hash(tag)
    return isnothing(bs) ? String(find_git_ref(wl)) : "$(find_git_ref(wl)) (bs $(find_bs_ref(bs)))"
end
# Hashes of a run and the names of their refs, which the --speedup_base values of compare.jl match
function run_hashes(tag)
    wl, bs = split_hash(tag)
    hashes = [wl, find_git_ref(wl)]
    isnothing(bs) || push!(hashes, bs, find_bs_ref(bs))
    return String.(hashes)
end
hostname = gethostname()

# A GPU --backend loads its package (CUDA, AMDGPU) from the environment benchmark.sh makes for it, gpu/CUDA or gpu/AMDGPU
backend_str = Dict(Array => "CPUx"*@sprintf("%.2d", Threads.nthreads()))
backend_arg = isnothing(iarg("--backend=", ARGS)) ? "Array" : arg_value("--backend=", ARGS)
gpu_pkg = Dict("CuArray" => "CUDA", "ROCArray" => "AMDGPU")
haskey(gpu_pkg, backend_arg) && isnothing(Base.find_package(gpu_pkg[backend_arg])) && error("--backend=$(backend_arg) needs " *
    "$(gpu_pkg[backend_arg]): run with --project=$(joinpath(dirname(@__DIR__), "gpu", gpu_pkg[backend_arg])) (made by benchmark.sh)")
backend_arg == "CuArray" && (using CUDA: CuArray, allowscalar; backend_str[CuArray] = "GPU-NVIDIA"; allowscalar(false))
backend_arg == "ROCArray" && (using AMDGPU: ROCArray, allowscalar; backend_str[ROCArray] = "GPU-AMD"; allowscalar(false))

# The environment of a run, saved next to its JSON files (benchmark.jl) so that the results can be reproduced: the resolved
# Manifest, one file per distinct Manifest named Manifest-<Julia version>-<environment>-<content hash>.toml, and
# environments.toml, which gives each JSON file its Manifest and the WaterLily preferences (LocalPreferences.toml).
using SHA, TOML
function active_manifest()  # the Manifest Julia loads: a versioned one wins
    project = dirname(Base.active_project())
    versioned = joinpath(project, "Manifest-v$(VERSION.major).$(VERSION.minor).toml")
    return isfile(versioned) ? versioned : joinpath(project, "Manifest.toml")
end
# A package developed from a local clone (WaterLily from $WATERLILY_DIR, BiotSavartBCs with -bs) gets the path of a clone
# next to the Manifest, `<name>.jl`, and the commit of the clone it ran from (`clone-commit`, which Pkg ignores), so the
# Manifest does not depend on the machine and says which code ran.
function portable_manifest(file)
    lines, name = readlines(file), ""
    for (i, line) in enumerate(lines)
        m = match(r"^\[\[(?:deps\.)?(.+)\]\]$", line); isnothing(m) || (name = m[1])
        m = match(r"^path = \"(.*)\"$", line); isnothing(m) && continue
        dir = unescape_string(m[1]); isabspath(dir) || (dir = joinpath(dirname(file), dir))
        lines[i] = "path = \"$name.jl\""
        ispath(joinpath(dir, ".git")) || continue
        lines[i] *= "\nclone-commit = \"$(short_hash(dir))\""
        isempty(read(`git -C $dir status --porcelain --untracked-files=no`, String)) || (lines[i] *= "\nclone-changes = true")
    end
    return join(lines, '\n') * '\n'
end
function save_environment(dir, json)
    text = portable_manifest(active_manifest())
    manifest = "Manifest-$(VERSION)-$(get(gpu_pkg, backend_arg, "cpu"))-$(bytes2hex(sha256(text))[1:8]).toml"
    isfile(joinpath(dir, manifest)) || write(joinpath(dir, manifest), text)
    entry = Dict{String,Any}("manifest" => manifest)
    preferences = joinpath(dirname(Base.active_project()), "LocalPreferences.toml")
    isfile(preferences) && (entry["preferences"] = TOML.parsefile(preferences))
    index = joinpath(dir, "environments.toml")
    environments = isfile(index) ? TOML.parsefile(index) : Dict{String,Any}()
    environments[json] = entry
    open(index, "w") do io
        println(io, "# The environment of each benchmark file of this directory, written by benchmark.jl\n")
        TOML.print(io, environments; sorted=true)
    end
end

# Plotting packages (Plots, Makie, ...) live in their own environment, plotting/, so that benchmarking (and CI) never
# installs them. Scripts that plot stack it on the load path with this, before `using` them.
function use_plotting_env()
    env = joinpath(dirname(@__DIR__), "plotting")
    any(f -> startswith(f, "Manifest") && endswith(f, ".toml"), readdir(env)) || error(
        "The plotting environment $(env) is not instantiated. Run once: julia --project=$(env) -e 'using Pkg; Pkg.instantiate()'")
    env in LOAD_PATH || push!(LOAD_PATH, env)
end

# Find files utils: the JSON files under `dir` whose path matches one of the patterns (the data directories also
# hold the Manifests of the runs, see save_environment)
using Glob
function rdir(dir, patterns)
    results = String[]
    patterns = [Glob.FilenameMatch("*" * p * "*") for p in patterns]
    for (root, _, files) in walkdir(dir)
        fpaths = joinpath.(root, filter(endswith(".json"), files))
        length(fpaths) == 0 && continue
        for p in patterns
            push!(results,fpaths[occursin.(Ref(p),fpaths)]...)
        end
    end
    return unique(results)
end

# Benchmark and sizes
all_cases = String["tgv", "tgv-periodic", "sphere", "sphere-biotsavart", "cylinder", "cylinder-biotsavart", "jelly-biotsavart", "donut"]
tests_dets = Dict(
    "tgv" => Dict("size" => (1, 1, 1), "title" => "TGV"),
    "tgv-periodic" => Dict("size" => (1, 1, 1), "title" => "Periodic TGV"),
    "sphere" => Dict("size" => (16, 6, 6), "title" => "Sphere"),
    "sphere-biotsavart" => Dict("size" => (16, 6, 6), "title" => "Sphere, Biot-Savart BCs"),
    "cylinder" => Dict("size" => (9, 6, 2), "title" => "Moving cylinder"),
    "cylinder-biotsavart" => Dict("size" => (9, 6, 2), "title" => "Moving cylinder, Biot-Savart BCs"),
    "donut" => Dict("size" => (2, 1, 1), "title" => "Donut"),
    "jelly-biotsavart" => Dict("size" => (1, 1, 4), "title" => "Jelly, Biot-Savart BCs"),
)

# Time [tU/L] to a developed flow (develop.jl): 10 jelly periods, half the ~20 TU tgv run, 100 for bluff bodies
develop_time = Dict(
    "tgv" => 10.0, "tgv-periodic" => 10.0, "sphere" => 100.0, "sphere-biotsavart" => 100.0, "cylinder" => 100.0,
    "cylinder-biotsavart" => 100.0, "donut" => 100.0, "jelly-biotsavart" => 10*Float64(π),
)

# Sizes of the developed-flow checkpoints, the same as the DEF_LOG2P defaults of benchmark.sh
checkpoint_log2p = Dict(
    "tgv" => (6,7), "tgv-periodic" => (6,7), "sphere" => (3,4), "sphere-biotsavart" => (3,4), "cylinder" => (4,5),
    "cylinder-biotsavart" => (4,5), "donut" => (5,6), "jelly-biotsavart" => (5,6),
)

# CLA of develop.jl and visualize.jl: all cases at their checkpoint sizes in Float32, unless ARGS say otherwise
function parse_checkpoint_cla(args)
    any(>(0), partials_arg(args)) && error("Checkpoints hold values only: AD runs (--partials) start from the plain ones, so leave --partials out here.")
    cases = parse_cla(args; cases=all_cases)[1]
    return parse_cla(args; cases, log2p=[checkpoint_log2p[c] for c in cases], ftype=fill(Float32, length(cases)),
                     backend=Array, data_dir="checkpoints/")
end
