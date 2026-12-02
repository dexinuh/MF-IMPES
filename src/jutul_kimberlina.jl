# Fully implicit JutulDarcy GPU reference solver for CO2–brine flow.
# Default case: 3650 days of injection and 3650 days of shut-in.
# --smoke runs one injection day and one shut-in day on the selected grid.
# Comparison snapshots use (time, z, y, x) ordering.
# The default relative linear solver tolerance is 1e-7.
# simulation_call_seconds measures the elapsed simulate_reservoir call.
# JUTUL_SAMPLE_MEMORY=1 enables GPU-memory sampling. Reservoir and injector
# solves run on the device; facility controls and I/O may use the CPU.

VERSION >= v"1.10" || error("Use Julia 1.10 or newer for JutulDarcy 0.4.")
using Jutul, JutulDarcy
using NPZ
using Plots
using Printf
using Plots.PlotMeasures
using CUDA
import JutulDarcy: brooks_corey_relperm, PhaseRelativePermeability, KilloughHysteresis, ReservoirRelativePermeabilities, add_relperm_parameters!

ENV["GKSwstype"] = "100"  


jd_version = Base.pkgversion(JutulDarcy)
(jd_version !== nothing && jd_version >= v"0.4.0") ||
    error("Activate the JutulDarcy 0.4 full-GPU environment.")
println("Julia: ", VERSION, " | JutulDarcy: ", jd_version,
        " | Jutul: ", Base.pkgversion(Jutul), " | CUDA.jl: ", Base.pkgversion(CUDA))
# Both backends use the same source terms, rock, fluids and boundaries.
# Select the backend before initializing the device.

# Sample GPU memory for this Julia process.
mutable struct GPUMonitor
    peak_mb::Union{Nothing, Float64}
    running::Bool
    has_nvidia::Bool
    task::Union{Nothing, Task}
end

function sample_gpu_memory!(monitor)
    try
        output = read(`nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv,noheader,nounits`, String)
        process_mib = 0.0
        found = false
        for row in split(output, '\n')
            fields = strip.(split(row, ','))
            length(fields) == 2 || continue
            pid = tryparse(Int, fields[1])
            memory = tryparse(Float64, fields[2])
            if pid == getpid() && memory !== nothing
                process_mib += memory
                found = true
            end
        end
        if found
            previous = something(monitor.peak_mb, 0.0)
            monitor.peak_mb = max(previous, process_mib)
        end
    catch
        # Use an unavailable value when the GPU-memory query fails.
    end
end

function start_gpu_monitor()
    enabled = get(ENV, "JUTUL_SAMPLE_MEMORY", "0") == "1" && get(ENV, "PAPER_BACKEND", "gpu") == "gpu"
    available = enabled && Sys.which("nvidia-smi") !== nothing
    monitor = GPUMonitor(nothing, true, available, nothing)
    if available
        sample_gpu_memory!(monitor)
        monitor.task = @async begin
            while monitor.running
                sample_gpu_memory!(monitor)
                sleep(0.1)
            end
        end
    end
    return monitor
end

function stop_gpu_monitor!(monitor)
    monitor.running = false
    if monitor.task !== nothing
        wait(monitor.task)
    end
    return monitor
end

# CLI override for consistent parameter sweeps and common output schedules.
# Physics, boundary treatment, and full-GPU solver are unchanged.
function parse_paper_args(argv)
    opts = Dict{String,Any}("input"=>"reservoir_data_3d.npz", "smoke"=>false,
        "days"=>7300.0, "injection_days"=>3650.0, "report_days"=>365.0,
        "rtol"=>1e-7, "arch"=>"gpu", "rate"=>500000.0, "well_i"=>nothing, "well_j"=>nothing, "well_k_start"=>nothing, "well_k_end"=>nothing)
    i = 1
    while i <= length(argv)
        arg = argv[i]
        if arg == "--smoke"
            opts["smoke"] = true
        elseif arg == "--arch"
            i += 1
            i <= length(argv) || error("Missing --arch backend")
            argv[i] in ("cpu", "gpu") || error("--arch must be cpu or gpu")
            opts["arch"] = argv[i]
        elseif arg in ("--days", "--injection-days", "--report-days", "--rtol", "--rate", "--well-i", "--well-j", "--well-k-start", "--well-k-end")
            i += 1
            i <= length(argv) || error("Missing value after " * arg)
            key = replace(arg[3:end], "-" => "_")
            val = tryparse(Float64, argv[i])
            val === nothing && error("Not a number: " * argv[i])
            if startswith(key, "well_")
                isinteger(val) || error("Completion index must be an integer: " * argv[i])
                opts[key] = Int(val)
            else
                opts[key] = val
            end
        elseif startswith(arg,"--")
            error("Unsupported argument: " * arg)
        else
            opts["input"] == "reservoir_data_3d.npz" || error("Only one input NPZ path allowed")
            opts["input"] = arg
        end
        i += 1
    end
    if opts["smoke"]
        opts["days"] = 2.0
        opts["injection_days"] = 1.0
        opts["report_days"] = 1.0
    end
    all(isfinite(x) && x > 0 for x in (opts["days"],opts["report_days"],opts["rtol"],opts["rate"])) || error("Invalid nonpositive parameter")
    0 < opts["injection_days"] < opts["days"] || error("Invalid injection-days")
    return opts
end
const PAPER_ARGS = parse_paper_args(ARGS)
const RUN_ON_GPU = PAPER_ARGS["arch"] == "gpu"
if RUN_ON_GPU
    CUDA.functional() || error("CUDA is not functional on this compute node.")
    CUDA.allowscalar(false)
    CUDA.versioninfo()
    println("GPU: ", CUDA.name(CUDA.device()))
else
    println("Jutul CPU backend: ka_cpu | threads: ", Threads.nthreads())
end
as_scalar(v::Number) = v
as_scalar(v) = only(v)

function run_jutul_benchmark_3d()
    # ================= 1. strict SI units =================
    Darcy, bar, kg, meter, day, yr = si_units(:darcy, :bar, :kilogram, :meter, :day, :year)

    println("====== 1. Jutul-FIM (", RUN_ON_GPU ? "GPU" : "CPU", ") with equal CO2 SourceTerms ======")
    
    # ================= 2. Reading Geological Data and Building Grid =================
    data_path = PAPER_ARGS["input"]
    isfile(data_path) || error("Reservoir input not found: $data_path")
    smoke = PAPER_ARGS["smoke"]
    println("Input: ", abspath(data_path), " | smoke test: ", smoke)
    
    data = npzread(data_path)
    nx, ny, nz = Int(as_scalar(data["nx"])), Int(as_scalar(data["ny"])), Int(as_scalar(data["nz"]))
    dx_val, dy_val, dz_val = Float64(as_scalar(data["dx"])), Float64(as_scalar(data["dy"])), Float64(as_scalar(data["dz"]))
    
    dx, dy, dz = dx_val * meter, dy_val * meter, dz_val * meter
    # Update to true 3D Cartesian mesh
    g = CartesianMesh((nx, ny, nz), (dx * nx, dy * ny, dz * nz))
    nc = number_of_cells(g)
    println("Grid: ", (nx, ny, nz), " | cells: ", nc)
    
    phi = vec(data["poro"])
    Kx = vec(data["kx"]) .* (1e-3 * Darcy)
    Ky = vec(data["ky"]) .* (1e-3 * Darcy) 
    Kz = vec(data["kz"]) .* (1e-3 * Darcy)
    
    # Map 3D anisotropic permeability
    K = zeros(3, nc)
    K[1, :] .= Kx
    K[2, :] .= Ky
    K[3, :] .= Kz
    
    domain = reservoir_domain(g, porosity = phi, permeability = K)
    
    # ================= 3. Physical Fluids =================
    rho_w_underground = 1000.0 * (kg/meter^3)
    rho_c_underground = 630.0  * (kg/meter^3)  
    
    phases = (LiquidPhase(), VaporPhase())
    sys = ImmiscibleSystem(phases, reference_densities = [rho_w_underground, rho_c_underground])
    
    # Extract the SAME physical well cells as Taichi.
    # Taichi indices are zero-based; Julia/Jutul indices are one-based.
    wc = Int[]
    inj_i = isnothing(PAPER_ARGS["well_i"]) ? div(nx,2)+1 : PAPER_ARGS["well_i"]+1
    inj_j = isnothing(PAPER_ARGS["well_j"]) ? div(ny,2)+1 : PAPER_ARGS["well_j"]+1
    inj_k_start = isnothing(PAPER_ARGS["well_k_start"]) ? floor(Int,nz*.70)+1 : PAPER_ARGS["well_k_start"]+1
    inj_k_end = isnothing(PAPER_ARGS["well_k_end"]) ? floor(Int,nz*.72)+1 : PAPER_ARGS["well_k_end"]+1
    (2 <= inj_i <= nx-1 && 2 <= inj_j <= ny-1 && 1 <= inj_k_start <= inj_k_end <= nz) ||
        error("Invalid well completion supplied to Jutul")
    
    for cell in 1:nc
        I, J, K_idx = cell_ijk(g, cell)
        if I == inj_i && J == inj_j && K_idx >= inj_k_start && K_idx <= inj_k_end
            push!(wc, cell)
        end
    end
    isempty(wc) && error("Injector completion is empty. Check grid and completion indices.")
    # Kimberlina A/B: identical prescribed sources in every completion.
    # Unlike SimpleWell, source allocation is fixed and matches Taichi.
    model = setup_reservoir_model(domain, sys, backend = :csr)
    
    c_w = 4.4e-5 / bar  
    c_c = 1.0e-3 / bar  
    compressible_densities = ConstantCompressibilityDensities(
        p_ref = 100 * bar, 
        density_ref = [rho_w_underground, rho_c_underground], 
        compressibility = [c_w, c_c]
    )
    replace_variables!(model.models[:Reservoir], PhaseMassDensities = compressible_densities)
    
    S_wirr = 0.2
    S_cr_drain = 0.1
    S_cr_imb = 0.25

    so = range(0, 1, 100)
    tab_krw = map(s -> s <= S_wirr ? 0.0 : ((s - S_wirr)/(1.0 - S_wirr))^2, so)
    krog = PhaseRelativePermeability(so, tab_krw, label = :og)

    sg = range(0, 1, 100)
    tab_krg_drain = map(s -> s <= S_cr_drain ? 0.0 : min(1.0, ((s - S_cr_drain)/(1.0 - S_wirr - S_cr_drain))^2), sg)
    krg_drain = PhaseRelativePermeability(sg, tab_krg_drain, label = :g)

    tab_krg_imb = map(s -> s <= S_cr_imb ? 0.0 : min(1.0, ((s - S_cr_imb)/(1.0 - S_wirr - S_cr_imb))^3), sg)
    krg_imb = PhaseRelativePermeability(sg, tab_krg_imb, label = :g)

    relperm = ReservoirRelativePermeabilities(g = (krg_drain, krg_imb), og = krog, hysteresis_g = KilloughHysteresis())
    replace_variables!(model.models[:Reservoir], RelativePermeabilities = relperm)
    add_relperm_parameters!(model)
    
    # Shared compressible hydrostatic pressure (bar), at cell centers.
    depth_m = ((1:nz) .- 0.5) .* dz_val
    arg = -4.4e-5 .* 1000.0 .* 9.80665e-5 .* depth_m
    all(arg .> -1.0) || error("Invalid compressible hydrostatic depth")
    p_expected = 100.0 .- log1p.(arg) ./ 4.4e-5
    p_by_depth = p_expected
    if haskey(data, "p0_bar_z")
        p_by_depth = vec(data["p0_bar_z"])
        length(p_by_depth) == nz || error("p0_bar_z depth dimension mismatch")
        all(isfinite.(p_by_depth)) || error("Invalid p0_bar_z")
        all(abs.(p_by_depth .- p_expected) .<= 1e-9) ||
            error("p0_bar_z differs from compressible hydrostatic pressure")
    end
    p0 = zeros(nc)
    for cell in 1:nc
        _, _, k = cell_ijk(g, cell)
        p0[cell] = p_by_depth[k] * bar
    end
    println("Hydrostatic initialization: compressible")

    state0 = setup_reservoir_state(model, Pressure = p0, Saturations = [1.0, 0.0])
    parameters = setup_parameters(model)
    
    mu_w = 1.0 * 1e-3  
    mu_c = 0.05 * 1e-3 
    parameters[:Reservoir][:PhaseViscosities] = repeat([mu_w, mu_c], 1, nc)

    # ================= 4. Production Control (3D Mass Targets) =================
    tons_per_year = PAPER_ARGS["rate"]
    mass_rate_3d_kg_per_day = (tons_per_year * 1000.0) / 365.0
    
    rho_co2_surface = 630.0 
    # Directly utilize the 3D mass rate (no y-thickness division needed)
    vol_rate_SI = (mass_rate_3d_kg_per_day / rho_co2_surface) / day
    
    # Equal per-completion rate at reference CO2 density.
    # StandardVolumeSource is converted to phase mass by Jutul.
    q_ref_per_cell = vol_rate_SI / length(wc)
    source_active = [SourceTerm(c, q_ref_per_cell;
        type = StandardVolumeSource, fractional_flow = [0.0, 1.0]) for c in wc]
    source_shut = typeof(source_active)()
    println("Equal cell CO2 SourceTerms: ", length(wc), " active completions; ",
            "well zero-based ", (inj_i-1, inj_j-1, inj_k_start-1, inj_k_end-1),
            "; total ", tons_per_year, " tonnes/year")
    
    # Outer boundaries (X and Y faces) for pressure boundary conditions
    boundary_cells = Int[]
    for cell in 1:nc
        I, J, K_idx = cell_ijk(g, cell)
        if I == 1 || I == nx || J == 1 || J == ny
            push!(boundary_cells, cell)
        end
    end
    bc = flow_boundary_condition(boundary_cells, domain, p0[boundary_cells], fractional_flow = [1.0, 0.0])
    
    # Same fixed-initial-pressure side boundary in both phases, Z no-flow.
    force_active = setup_reservoir_forces(model; sources = source_active, bc = bc)
    force_shut   = setup_reservoir_forces(model; sources = source_shut, bc = bc)
    
    # ================= 5. Numerical Simulation =================
    days_inj = PAPER_ARGS["injection_days"]
    total_days = PAPER_ARGS["days"]
    days_shut = total_days - days_inj

    # Common physical comparison schedule.
    comparison_interval_days = PAPER_ARGS["report_days"]
    comparison_times_days = nothing
    comparison_output_file = RUN_ON_GPU ?
        (smoke ? "jutul_comparison_data_3d_fullgpu_smoke.npz" : "jutul_comparison_data_3d_fullgpu.npz") :
        (smoke ? "jutul_comparison_data_3d_cpu_smoke.npz" : "jutul_comparison_data_3d_cpu.npz")

    # Example explicit schedule:
    # comparison_times_days = [365.0, 730.0, 3650.0, 7300.0]

    0.0 < days_inj <= total_days || error(
        "days_inj must satisfy 0 < days_inj <= total_days"
    )

    if comparison_times_days === nothing
        comparison_interval_days > 0 || error(
            "comparison_interval_days must be > 0"
        )
        target_times_days = collect(
            comparison_interval_days:
            comparison_interval_days:
            total_days
        )
    else
        target_times_days = Float64.(comparison_times_days)
        invalid_times = filter(
            x -> !isfinite(x) || x <= 0.0 || x > total_days + 1e-10,
            target_times_days
        )
        isempty(invalid_times) || error(
            "comparison_times_days contains invalid times " *
            "$(invalid_times). Every time must satisfy " *
            "0 < time <= total_days ($(total_days))."
        )
    end

    append!(target_times_days, [days_inj, total_days])

    target_times_days = sort(unique(filter(
        x -> isfinite(x) && x > 0.0 && x <= total_days + 1e-10,
        target_times_days
    )))

    isempty(target_times_days) && error(
        "No valid comparison output times were generated."
    )

    # Jutul needs time-step LENGTHS, not cumulative times.
    time_steps_days = diff(vcat(0.0, target_times_days))
    time_steps = time_steps_days .* day

    # days_inj is included exactly, so no step crosses the control change.
    forces_list = Any[]
    step_end_day = 0.0

    for dt_days in time_steps_days
        step_end_day += dt_days
        if step_end_day <= days_inj + 1e-10
            push!(forces_list, force_active)
        else
            push!(forces_list, force_shut)
        end
    end

    inj_end_idx = findfirst(
        x -> isapprox(x, days_inj; atol=1e-8, rtol=0.0),
        target_times_days
    )

    inj_end_idx === nothing && error(
        "Injection-end time is missing from comparison schedule."
    )

    println("Comparison times (days): ", target_times_days)
    println("Comparison array order: (time, z, y, x)")
    println(
        "Common X-Z heatmap uses zero-based Y index: ",
        inj_j - 1
    )

    println("\n====== 2. Simulation Started ======")
    gpu_monitor = start_gpu_monitor()
    if gpu_monitor.has_nvidia
        println("Process GPU-memory sampling enabled. Use JUTUL_SAMPLE_MEMORY=0 for timing-only runs.")
    end
    result = nothing
    total_time = NaN
    try
        if RUN_ON_GPU; CUDA.synchronize(); end
        time_start_ns = time_ns()
        common_opts = (rtol = PAPER_ARGS["rtol"], float_type = Float64,
                       linear_float_type = Float64, output_substates = false, info_level = 1)
        # Use KA-CPU ILU0 on CPU and the vendor ILU smoother in CUDA mode.
        backend_opts = RUN_ON_GPU ?
            (mode = :ka_cuda, linear_solver_backend = :auto, precond = :ilu0,
             linear_solver_arg = (smoother_type = :vendor_ilu,)) :
            (mode = :ka_cpu, linear_solver_backend = :auto, precond = :ilu0)
        result = simulate_reservoir(state0, model, time_steps;
                 parameters = parameters, forces = forces_list,
                 common_opts..., backend_opts...)
        if RUN_ON_GPU; CUDA.synchronize(); end
        total_time = (time_ns() - time_start_ns) / 1e9
    finally
        stop_gpu_monitor!(gpu_monitor)
    end
    peak_ram_mb = Sys.maxrss() / (1024 * 1024)
    wd, states, t = result

    # Read the execution configuration from the simulator.
    simulator = result.extra[:simulator]
    gpu_context = simulator.model.models[:Reservoir].context
    @assert gpu_context isa Jutul.KernelAbstractionsContext
    if RUN_ON_GPU
        @assert gpu_context.backend isa CUDA.CUDABackend
        @assert Jutul.group_execution_mode(simulator.model, :Reservoir) == Jutul.SolveFullyOnDevice
    else
        @assert !(gpu_context.backend isa CUDA.CUDABackend)
    end
    println("Reservoir backend: ", typeof(gpu_context.backend))
    println("Reservoir execution mode: ", RUN_ON_GPU ? "GPU SolveFullyOnDevice" : "CPU KA kernel", "; equal cell source terms")
    for name in keys(simulator.model.models)
        println(name, " execution policy: ", Jutul.group_execution_mode(simulator.model, name))
    end
    rstate = simulator.storage.Reservoir.state
    println("Pressure storage: ", typeof(rstate.Pressure))
    println("Saturation storage: ", typeof(rstate.Saturations))
    println("Density storage: ", typeof(rstate.PhaseMassDensities))

    @printf("Simulation-call elapsed time: %.4f s\n", total_time)
    @printf("Process lifetime peak RSS at simulation end: %.2f MiB\n", peak_ram_mb)
    if gpu_monitor.peak_mb !== nothing
        @printf("Sampled process GPU memory peak: %.2f MiB\n", gpu_monitor.peak_mb)
    else
        println("Process GPU memory peak: unavailable or sampling disabled")
    end

    # Save full 3D validation arrays AFTER solver timing.
    nt = length(states)

    nt == length(target_times_days) || error(
        "Jutul returned $(nt) states, but " *
        "$(length(target_times_days)) comparison times were requested."
    )

    actual_times_days = Float64.(collect(t)) ./ day
    length(actual_times_days) == nt || error("State/time length mismatch.")
    all(isapprox.(actual_times_days, target_times_days; atol=1e-8, rtol=1e-10)) ||
        error("Returned output times do not match the requested comparison schedule.")

    pressure_bar_all = Array{Float64}(undef, nt, nz, ny, nx)
    saturation_all = Array{Float64}(undef, nt, nz, ny, nx)

    for n in 1:nt
        p_xyz = reshape(Array(states[n][:Pressure]), nx, ny, nz)
        s_xyz = reshape(Array(states[n][:Saturations])[2, :], nx, ny, nz)

        pressure_bar_all[n, :, :, :] .= (
            permutedims(p_xyz, (3, 2, 1)) ./ 1e5
        )

        saturation_all[n, :, :, :] .= (
            permutedims(s_xyz, (3, 2, 1))
        )
    end

    p0_xyz = reshape(p0, nx, ny, nz)
    p0_bar_zyx = permutedims(p0_xyz, (3, 2, 1)) ./ 1e5

    npzwrite(
        comparison_output_file,
        Dict(
            "times_days" => target_times_days,
            "pressure_bar" => pressure_bar_all,
            "saturation" => saturation_all,
            "p0_bar" => p0_bar_zyx,
            "nx" => [nx],
            "ny" => [ny],
            "nz" => [nz],
            "dx" => [dx_val],
            "dy" => [dy_val],
            "dz" => [dz_val],
            "injection_days" => [days_inj],
            "total_days" => [total_days],
            # Save zero-based index for Python post-processing.
            "slice_y_index" => [inj_j - 1],
        )
    )

    println(
        "✅ 3D comparison data saved as '",
        comparison_output_file,
        "'"
    )
    println(
        "   snapshots: ",
        nt,
        ", array shape: ",
        size(pressure_bar_all),
        " (time, z, y, x)"
    )

    # ================= 6. Mass Balance Check =================
    println("\n====== 3. Simulation Completed & CO2 Inventory ======")
    
    total_injected_kg = mass_rate_3d_kg_per_day * days_inj
    # The lateral pressure boundaries allow CO2 exchange.
    co2_mass_array = Array(last(states)[:TotalMasses])[2, :] 
    accumulated_kg = sum(co2_mass_array)
    error_kg = abs(total_injected_kg - accumulated_kg)
    error_pct = total_injected_kg > 0 ? (error_kg / total_injected_kg) * 100.0 : 0.0
    
    println("\n================ CO2 Inventory ================")
    @printf("Total Injected Mass:     %15.2f kg\n", total_injected_kg)
    @printf("Accumulated Mass:   %15.2f kg\n", accumulated_kg)
    @printf("Injection-inventory difference:              %15.2f kg (%.6f%%)\n", error_kg, error_pct)
    println("==============================================\n")
    
    # ================= 7. Comparison plots =================
    println("Comparison plots: see docs/REPRODUCE.md in the MF-IMPES repository.")

    open("jutul_run_stats.csv", "w") do io
        println(io, "simulation_call_seconds,process_peak_rss_mib,sampled_process_gpu_peak_mib,linear_rtol,grid_cells,days,injection_days,report_days")
        gpu = isnothing(gpu_monitor.peak_mb) ? "" : string(gpu_monitor.peak_mb)
        println(io, string(total_time, ",", peak_ram_mb, ",", gpu, ",", PAPER_ARGS["rtol"], ",", nc, ",", total_days, ",", days_inj, ",", comparison_interval_days))
    end


end

run_jutul_benchmark_3d()
