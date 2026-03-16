module Scheduler
export get_daa_schedule, get_ida_schedule, get_idc_schedule

using JuMP
using HiGHS
using Plots

# This module comprises a JuMP optimization model to schedule the operation of a photovoltaic (PV) system combined 
# with a battery energy storage system (BESS) charged by the PV system only in accordance with the German Innovationsausschreibung.
# The model optimizes the charging and discharging of the BESS to maximize the economic benefit from the PV output and 
# DAA prices, while adhering to various constraints such as power limits, storage capacity, and efficiency.
# In two following steps, the DAA schedule can be sequentially renewed based on IDA and IDC market prices, in order to maximize overall profit.

# Default solver configuration
const DEFAULT_SOLVER = HiGHS.Optimizer

function get_daa_schedule(pv_output::Vector{Float64}, daa::Vector{Float64}, market_premium::Vector{Float64}, 
                         p_limit::Float64, storage_capacity::Float64, p_charge_max::Float64, p_discharge_max::Float64;
                         number_of_cycles::Int=2, efficiency::Float64=0.95, start_soc::Float64=0.0, end_soc::Float64=0.0,
                         solver=DEFAULT_SOLVER)
    """    
    Function to get the DAA schedule for the PV and BESS combination.
    This function initializes the JuMP model, sets up the variables, constraints, and objective function,
    and then solves the optimization problem.
    
    Parameters:
    ------------
    pv_output (Vector{Float64}): Vector of PV output values for each time step.
    daa (Vector{Float64}): Vector of DAA prices for each time step.
    market_premium (Vector{Float64}): Vector of market premia.
    p_limit (Float64): Maximum injection power limit.
    storage_capacity (Float64): Maximum storage capacity of the BESS.
    p_charge_max (Float64): Maximum charging power of the BESS.
    p_discharge_max (Float64): Maximum discharging power of the BESS.
    number_of_cycles (Int): Maximum number of cycles for the BESS.
    efficiency (Float64): Charge and discharge efficiency of the BESS.
    start_soc (Float64): Initial state of charge of the BESS.
    end_soc (Float64): End state of charge of the BESS.
    solver: JuMP-compatible solver (default: HiGHS.Optimizer)

    
    Returns:
    -----------
    Tuple: A tuple containing the PV output, DAA prices, charge power, discharge power, state of charge, curtailed power, and injection power.
    """
    
    # Get the number of time steps
    num_time_steps = length(daa)

    # Ensure all arrays have the same length
    if length(daa) != length(pv_output) || length(market_premium) != length(daa)
        error("DAA, PV output, and market premium data must have the same length.")
    end

    # Initialize the model
    model = Model(solver)

    # Time indices (Julia is 1-indexed)
    T = 1:num_time_steps
    T_plus_1 = 1:(num_time_steps + 1)

    # Decision variables
    @variable(model, p_charge_daa[t in T] >= 0)      # Charging power for DAA
    @variable(model, p_discharge_daa[t in T] >= 0)   # Discharging power for DAA
    @variable(model, p_curtailed_daa[t in T] >= 0)   # Curtailed power for DAA
    @variable(model, p_inject_daa[t in T] >= 0)      # Injection power for DAA
    @variable(model, soc[t in T_plus_1] >= 0)        # State of charge
    @variable(model, z[t in T], Bin)                 # Binary variable for charge/discharge interlocking
    @variable(model, v[t in T], Bin)                 # Binary variable for curtailment/discharging interlocking

    ##### State of charge constraints #####
    @constraint(model, state_of_charge[t in T], 
        soc[t + 1] == soc[t] + p_charge_daa[t] * 0.25 * efficiency - p_discharge_daa[t] * 0.25 / efficiency)

    @constraint(model, maximum_soc[t in T_plus_1], soc[t] <= storage_capacity)

    @constraint(model, cycle_charge_limit, 
        sum(p_charge_daa[t] * 0.25 for t in T) <= number_of_cycles * storage_capacity)

    @constraint(model, start_soc_constraint, soc[1] == start_soc)
    @constraint(model, end_soc_constraint, soc[num_time_steps + 1] == end_soc)

    ##### Injection power constraints #####
    @constraint(model, minimum_injection_power[t in T],
        p_discharge_daa[t] + pv_output[t] - p_curtailed_daa[t] - p_charge_daa[t] >= 0)

    @constraint(model, maximum_injection_power[t in T],
        p_discharge_daa[t] + pv_output[t] - p_curtailed_daa[t] - p_charge_daa[t] <= p_limit)

    ##### Charge and discharge constraints #####
    @constraint(model, p_charge_max_constraint[t in T], p_charge_daa[t] <= p_charge_max)
    @constraint(model, p_discharge_max_constraint[t in T], p_discharge_daa[t] <= p_discharge_max)

    ##### Curtailment constraints #####
    @constraint(model, curtailment_max[t in T], p_curtailed_daa[t] <= pv_output[t])

    ##### Interlocking constraints #####
    # Prevent simultaneous charging and discharging
    @constraint(model, p_charge_discharge_interlocking[t in T], 
        p_charge_daa[t] <= p_charge_max * z[t])
    
    @constraint(model, p_discharge_charge_interlocking[t in T], 
        p_discharge_daa[t] <= p_discharge_max * (1 - z[t]))

    # Prevent simultaneous curtailing and discharging
    @constraint(model, p_curtail_discharge_interlocking[t in T], 
        p_curtailed_daa[t] <= pv_output[t] * (1 - v[t]))

    @constraint(model, p_discharge_curtail_interlocking[t in T], 
        p_discharge_daa[t] <= p_discharge_max * v[t])

    ##### Injection power definition #####
    @constraint(model, injection_power[t in T], 
        p_inject_daa[t] == p_discharge_daa[t] + pv_output[t] - p_curtailed_daa[t] - p_charge_daa[t])

    ##### Objective function ##### 
    @objective(model, Max, 
        sum((daa[t] + market_premium[t]) / 4 * p_inject_daa[t] for t in T))

    ##### Solve the model #####
    optimize!(model)

    # Check the results
    if termination_status(model) == MOI.OPTIMAL
        println("Optimal solution found.")
    else
        println("Solver did not find an optimal solution. Termination status: ", termination_status(model))
    end

    # Extract the results
    p_charge_daa_result = [value(p_charge_daa[t]) for t in T]
    p_discharge_daa_result = [value(p_discharge_daa[t]) for t in T]
    p_curtailed_daa_result = [value(p_curtailed_daa[t]) for t in T]
    p_inject_daa_result = [value(p_inject_daa[t]) for t in T]
    soc_result = [value(soc[t]) for t in 1:num_time_steps]

    return pv_output, daa, market_premium, p_charge_daa_result, p_discharge_daa_result, soc_result, p_curtailed_daa_result, p_inject_daa_result
end

function get_ida_schedule(ida::Vector{Float64}, market_premium::Vector{Float64}, pv_output::Vector{Float64}, 
                         p_limit::Float64, storage_capacity::Float64, p_charge_max::Float64, p_discharge_max::Float64, 
                         p_charge_daa::Vector{Float64}, p_discharge_daa::Vector{Float64}, p_curtailed_daa::Vector{Float64};
                         number_of_cycles::Int=2, efficiency::Float64=0.95, start_soc::Float64=0.0, end_soc::Float64=0.0,
                         solver=DEFAULT_SOLVER)
    """
    Get the IDA schedule for the PV and BESS combination.
   
    Parameters:
    ----------
    ida (Vector{Float64}): Vector of IDA prices for each time step.
    market_premium (Vector{Float64}): Vector of market premia.
    pv_output (Vector{Float64}): The PV output for each time step.
    p_limit (Float64): The power limit for the BESS.
    storage_capacity (Float64): The storage capacity of the BESS.
    p_charge_max (Float64): The maximum charging power for the BESS.
    p_discharge_max (Float64): The maximum discharging power for the BESS.
    p_charge_daa (Vector{Float64}): The DAA charges for the BESS.
    p_discharge_daa (Vector{Float64}): The DAA discharges for the BESS.
    p_curtailed_daa (Vector{Float64}): The power curtailments for PV from DAA schedule.
    number_of_cycles (Int): The number of charge/discharge cycles (default is 2).
    efficiency (Float64): The efficiency of the BESS (default is 0.95).
    start_soc (Float64): The initial state of charge (default is 0.0).
    end_soc (Float64): The final state of charge (default is 0.0).
    solver: JuMP-compatible solver (default: HiGHS.Optimizer)
    
    Returns:
    --------
    Tuple containing: ida, p_charge_ida, p_discharge_ida, p_close_charge_daa, p_close_discharge_daa, 
    p_curtailed_ida, p_close_curtailed_daa, p_curtailed_daa_ida, p_charge_daa_ida, p_discharge_daa_ida, soc_ida, p_inject_ida
    """
    # Get the number of time steps
    num_time_steps = length(ida)

    # Ensure all arrays have the same length
    if length(ida) != length(pv_output)
        error("IDA and PV output data must have the same length.")
    end

    # Initialize the model
    model = Model(solver)

    # Time indices
    T = 1:num_time_steps
    T_plus_1 = 1:(num_time_steps + 1)

    # Decision variables
    @variable(model, p_charge_ida[t in T] >= 0)
    @variable(model, p_discharge_ida[t in T] >= 0)
    @variable(model, p_curtailed_ida[t in T] >= 0)
    @variable(model, p_close_charge_daa[t in T] >= 0)
    @variable(model, p_close_discharge_daa[t in T] >= 0)
    @variable(model, p_close_curtailed_daa[t in T] >= 0)
    @variable(model, soc[t in T_plus_1] >= 0)
    @variable(model, p_inject_ida[t in T] >= 0)
    @variable(model, z[t in T], Bin)   # Binary variable for charge/discharge interlocking
    @variable(model, y[t in T], Bin)   # Binary variable for close_discharge/discharge interlocking
    @variable(model, x[t in T], Bin)   # Binary variable for close_charge/charge interlocking
    @variable(model, w[t in T], Bin)   # Binary variable for close_curtailment/curtailment interlocking
    @variable(model, v[t in T], Bin)   # Binary variable for curtailment/discharging interlocking

    ##### State of charge constraints #####
    @constraint(model, state_of_charge[t in T], 
        soc[t + 1] == soc[t] + p_charge_ida[t] * 0.25 * efficiency - p_discharge_ida[t] * 0.25 / efficiency -
        p_close_charge_daa[t] * 0.25 * efficiency + p_close_discharge_daa[t] * 0.25 / efficiency +
        p_charge_daa[t] * 0.25 * efficiency - p_discharge_daa[t] * 0.25 / efficiency)

    @constraint(model, maximum_soc[t in T_plus_1], soc[t] <= storage_capacity)

    @constraint(model, cycle_charge_limit,
        sum((p_charge_daa[t] + p_charge_ida[t] - p_close_charge_daa[t]) * 0.25 for t in T) <= number_of_cycles * storage_capacity)

    @constraint(model, start_soc_constraint, soc[1] == start_soc)
    @constraint(model, end_soc_constraint, soc[num_time_steps + 1] == end_soc)

    ##### Injection power constraints #####
    @constraint(model, minimum_injection_power[t in T],
        p_discharge_ida[t] - p_charge_ida[t] - p_curtailed_ida[t] +
        p_discharge_daa[t] - p_charge_daa[t] +
        p_close_charge_daa[t] - p_close_discharge_daa[t] +
        p_close_curtailed_daa[t] +
        pv_output[t] - p_curtailed_daa[t] >= 0)

    @constraint(model, maximum_injection_power[t in T],
        p_discharge_ida[t] - p_charge_ida[t] - p_curtailed_ida[t] +
        p_discharge_daa[t] - p_charge_daa[t] +
        p_close_charge_daa[t] - p_close_discharge_daa[t] +
        p_close_curtailed_daa[t] +
        pv_output[t] - p_curtailed_daa[t] <= p_limit)

    ##### Charge and discharge constraints #####
    @constraint(model, p_charge_max_constraint[t in T], 
        p_charge_ida[t] - p_close_charge_daa[t] + p_charge_daa[t] <= p_charge_max)
    
    @constraint(model, p_charge_min_constraint[t in T], 
        p_charge_ida[t] - p_close_charge_daa[t] + p_charge_daa[t] >= 0.0)

    @constraint(model, p_discharge_max_constraint[t in T], 
        p_discharge_ida[t] - p_close_discharge_daa[t] + p_discharge_daa[t] <= p_discharge_max)
    
    @constraint(model, p_discharge_min_constraint[t in T], 
        p_discharge_ida[t] - p_close_discharge_daa[t] + p_discharge_daa[t] >= 0.0)

    ##### Curtailment constraints #####
    @constraint(model, curtailment_max[t in T], 
        p_curtailed_ida[t] <= pv_output[t] - p_curtailed_daa[t] + p_close_curtailed_daa[t])

    ##### Closing constraints #####
    @constraint(model, close_curtailment_max[t in T], 
        p_close_curtailed_daa[t] <= p_curtailed_daa[t] * (1 - w[t]))

    @constraint(model, close_daa_discharge_max[t in T], 
        p_close_discharge_daa[t] <= p_discharge_daa[t] * (1 - y[t]))

    @constraint(model, close_daa_charge_max[t in T], 
        p_close_charge_daa[t] <= p_charge_daa[t] * (1 - x[t]))

    ##### Interlocking constraints #####
    # Prevent simultaneous charging and discharging
    @constraint(model, p_charge_discharge_interlocking[t in T], 
        p_charge_ida[t] <= p_charge_max * z[t])
    
    @constraint(model, p_discharge_charge_interlocking[t in T], 
        p_discharge_ida[t] <= p_discharge_max * (1 - z[t]))

    # Prevent closing and opening same asset simultaneously
    @constraint(model, p_charge_interlocking[t in T], 
        p_charge_ida[t] <= p_charge_max * x[t])

    @constraint(model, p_discharge_interlocking[t in T], 
        p_discharge_ida[t] <= p_discharge_max * y[t])

    @constraint(model, p_curtailment_interlocking[t in T], 
        p_curtailed_ida[t] <= (pv_output[t] - p_curtailed_daa[t]) * w[t])

    # Prevent simultaneous curtailing and discharging
    @constraint(model, p_curtail_discharge_interlocking[t in T], 
        p_curtailed_ida[t] <= pv_output[t] * (1 - v[t]))

    @constraint(model, p_discharge_curtail_interlocking[t in T], 
        p_discharge_ida[t] <= p_discharge_max * v[t])

    ##### Injection power definition #####
    @constraint(model, injection_power[t in T], 
        p_inject_ida[t] == p_discharge_ida[t] - p_charge_ida[t] +
        p_discharge_daa[t] - p_charge_daa[t] +
        p_close_charge_daa[t] - p_close_discharge_daa[t] +
        pv_output[t] - p_curtailed_daa[t] + p_close_curtailed_daa[t] - p_curtailed_ida[t])

    ##### Objective function #####
    @objective(model, Max, 
        sum(ida[t] / 4 * (p_discharge_ida[t] - p_charge_ida[t] + p_close_charge_daa[t] - 
        p_close_discharge_daa[t] + p_close_curtailed_daa[t] - p_curtailed_ida[t]) + 
        market_premium[t] / 4 * p_inject_ida[t] for t in T))

    ##### Solve the model #####
    optimize!(model)

    # Check the results
    if termination_status(model) == MOI.OPTIMAL
        println("Optimal solution found.")
    else
        println("Solver did not find an optimal solution. Termination status: ", termination_status(model))
    end

    # Extract the results
    p_charge_ida_result = [value(p_charge_ida[t]) for t in T]
    p_discharge_ida_result = [value(p_discharge_ida[t]) for t in T]
    p_curtailed_ida_result = [value(p_curtailed_ida[t]) for t in T]
    p_close_charge_daa_result = [value(p_close_charge_daa[t]) for t in T]
    p_close_discharge_daa_result = [value(p_close_discharge_daa[t]) for t in T]
    p_close_curtailed_daa_result = [value(p_close_curtailed_daa[t]) for t in T]
    soc_ida_result = [value(soc[t]) for t in 1:num_time_steps]
    p_inject_ida_result = [value(p_inject_ida[t]) for t in T]

    # Calculate total physical charges/discharges and curtailments
    p_charge_daa_ida = [p_charge_ida_result[t] - p_close_charge_daa_result[t] + p_charge_daa[t] for t in 1:num_time_steps]
    p_discharge_daa_ida = [p_discharge_ida_result[t] - p_close_discharge_daa_result[t] + p_discharge_daa[t] for t in 1:num_time_steps]
    p_curtailed_daa_ida = [p_curtailed_daa[t] - p_close_curtailed_daa_result[t] + p_curtailed_ida_result[t] for t in 1:num_time_steps]
    
    return ida, p_charge_ida_result, p_discharge_ida_result, p_close_charge_daa_result, p_close_discharge_daa_result, 
           p_curtailed_ida_result, p_close_curtailed_daa_result, p_curtailed_daa_ida, p_charge_daa_ida, p_discharge_daa_ida, 
           soc_ida_result, p_inject_ida_result
end

function get_idc_schedule(idc::Vector{Float64}, market_premium::Vector{Float64}, pv_output::Vector{Float64}, 
                         p_limit::Float64, storage_capacity::Float64, p_charge_max::Float64, p_discharge_max::Float64, 
                         p_charge_daa_ida::Vector{Float64}, p_discharge_daa_ida::Vector{Float64}, p_curtailed_daa_ida::Vector{Float64};
                         number_of_cycles::Int=2, efficiency::Float64=0.95, start_soc::Float64=0.0, end_soc::Float64=0.0,
                         solver=DEFAULT_SOLVER)
    """
    Get the IDC schedule for the PV and BESS combination.

    Parameters:
    ---------
    idc (Vector{Float64}): Vector of IDC prices for each time step.
    market_premium (Vector{Float64}): Vector of market premia.
    pv_output (Vector{Float64}): Vector of PV output values for each time step.
    p_limit (Float64): Power limit for charging/discharging.
    storage_capacity (Float64): Storage capacity of the battery.
    p_charge_max (Float64): Maximum charging power.
    p_discharge_max (Float64): Maximum discharging power.
    p_charge_daa_ida (Vector{Float64}): Vector of combined DAA and IDA charging power for each time step.
    p_discharge_daa_ida (Vector{Float64}): Vector of combined DAA and IDA discharging power for each time step.
    p_curtailed_daa_ida (Vector{Float64}): Vector of curtailment according to IDA schedule for each time step.
    number_of_cycles (Int): Number of charge/discharge cycles.
    efficiency (Float64): Efficiency of the battery.
    start_soc (Float64): Starting state of charge.
    end_soc (Float64): Ending state of charge.
    solver: JuMP-compatible solver (default: HiGHS.Optimizer)

    Returns:
    --------
    Tuple containing all IDC optimization results
    """
    
    # Get the number of time steps
    num_time_steps = length(idc)

    # Ensure all arrays have the same length
    if length(idc) != length(pv_output)
        error("IDC and PV output data must have the same length.")
    end

    # Initialize the model
    model = Model(solver)

    # Time indices
    T = 1:num_time_steps
    T_plus_1 = 1:(num_time_steps + 1)

    # Decision variables
    @variable(model, p_charge_idc[t in T] >= 0)
    @variable(model, p_discharge_idc[t in T] >= 0)
    @variable(model, p_curtailed_idc[t in T] >= 0)
    @variable(model, p_close_charge_daa_ida[t in T] >= 0)
    @variable(model, p_close_discharge_daa_ida[t in T] >= 0)
    @variable(model, p_close_curtailed_daa_ida[t in T] >= 0)
    @variable(model, soc[t in T_plus_1] >= 0)
    @variable(model, p_inject_idc[t in T] >= 0)
    @variable(model, z[t in T], Bin)   # Binary variable for charge/discharge interlocking
    @variable(model, y[t in T], Bin)   # Binary variable for close_discharge/discharge interlocking
    @variable(model, x[t in T], Bin)   # Binary variable for close_charge/charge interlocking
    @variable(model, w[t in T], Bin)   # Binary variable for close_curtailment/curtailment interlocking
    @variable(model, v[t in T], Bin)   # Binary variable for curtailment/discharging interlocking

    ##### State of charge constraints #####
    @constraint(model, state_of_charge[t in T], 
        soc[t + 1] == soc[t] + p_charge_idc[t] * 0.25 * efficiency - p_discharge_idc[t] * 0.25 / efficiency -
        p_close_charge_daa_ida[t] * 0.25 * efficiency + p_close_discharge_daa_ida[t] * 0.25 / efficiency +
        p_charge_daa_ida[t] * 0.25 * efficiency - p_discharge_daa_ida[t] * 0.25 / efficiency)

    @constraint(model, start_soc_constraint, soc[1] == start_soc)
    @constraint(model, end_soc_constraint, soc[num_time_steps + 1] == end_soc)
    @constraint(model, maximum_soc[t in T_plus_1], soc[t] <= storage_capacity)

    @constraint(model, cycle_charge_limit,
        sum((p_charge_daa_ida[t] + p_charge_idc[t] - p_close_charge_daa_ida[t]) * 0.25 for t in T) <= number_of_cycles * storage_capacity)

    ##### Injection power constraints #####
    @constraint(model, minimum_injection_power[t in T],
        p_discharge_idc[t] - p_charge_idc[t] - p_curtailed_idc[t] +
        p_discharge_daa_ida[t] - p_charge_daa_ida[t] +
        p_close_charge_daa_ida[t] - p_close_discharge_daa_ida[t] +
        p_close_curtailed_daa_ida[t] +
        pv_output[t] - p_curtailed_daa_ida[t] >= 0)

    @constraint(model, maximum_injection_power[t in T],
        p_discharge_idc[t] - p_charge_idc[t] - p_curtailed_idc[t] +
        p_discharge_daa_ida[t] - p_charge_daa_ida[t] +
        p_close_charge_daa_ida[t] - p_close_discharge_daa_ida[t] +
        p_close_curtailed_daa_ida[t] +
        pv_output[t] - p_curtailed_daa_ida[t] <= p_limit)

    ##### Charge and discharge constraints #####
    @constraint(model, p_charge_max_constraint[t in T], 
        p_charge_idc[t] - p_close_charge_daa_ida[t] + p_charge_daa_ida[t] <= p_charge_max)
    
    @constraint(model, p_charge_min_constraint[t in T], 
        p_charge_idc[t] - p_close_charge_daa_ida[t] + p_charge_daa_ida[t] >= 0.0)

    @constraint(model, p_discharge_max_constraint[t in T], 
        p_discharge_idc[t] - p_close_discharge_daa_ida[t] + p_discharge_daa_ida[t] <= p_discharge_max)
    
    @constraint(model, p_discharge_min_constraint[t in T], 
        p_discharge_idc[t] - p_close_discharge_daa_ida[t] + p_discharge_daa_ida[t] >= 0.0)

    ##### Curtailment constraints #####
    @constraint(model, curtailment_max[t in T], 
        p_curtailed_idc[t] <= pv_output[t] - p_curtailed_daa_ida[t] + p_close_curtailed_daa_ida[t])

    ##### Closing constraints #####
    @constraint(model, close_curtailment_max[t in T], 
        p_close_curtailed_daa_ida[t] <= p_curtailed_daa_ida[t] * (1 - w[t]))

    @constraint(model, close_daa_discharge_max[t in T], 
        p_close_discharge_daa_ida[t] <= p_discharge_daa_ida[t] * (1 - y[t]))

    @constraint(model, close_daa_charge_max[t in T], 
        p_close_charge_daa_ida[t] <= p_charge_daa_ida[t] * (1 - x[t]))

    ##### Interlocking constraints #####
    # Prevent simultaneous charging and discharging
    @constraint(model, p_charge_discharge_interlocking[t in T], 
        p_charge_idc[t] <= p_charge_max * z[t])
    
    @constraint(model, p_discharge_charge_interlocking[t in T], 
        p_discharge_idc[t] <= p_discharge_max * (1 - z[t]))

    # Prevent closing and opening same asset simultaneously
    @constraint(model, p_charge_interlocking[t in T], 
        p_charge_idc[t] <= p_charge_max * x[t])

    @constraint(model, p_discharge_interlocking[t in T], 
        p_discharge_idc[t] <= p_discharge_max * y[t])

    @constraint(model, p_curtailment_interlocking[t in T], 
        p_curtailed_idc[t] <= (pv_output[t] - p_curtailed_daa_ida[t]) * w[t])

    # Prevent simultaneous curtailing and discharging
    @constraint(model, p_curtail_discharge_interlocking[t in T], 
        p_curtailed_idc[t] <= pv_output[t] * (1 - v[t]))

    @constraint(model, p_discharge_curtail_interlocking[t in T], 
        p_discharge_idc[t] <= p_discharge_max * v[t])

    ##### Injection power definition #####
    @constraint(model, injection_power[t in T], 
        p_inject_idc[t] == p_discharge_idc[t] - p_charge_idc[t] +
        p_discharge_daa_ida[t] - p_charge_daa_ida[t] +
        p_close_charge_daa_ida[t] - p_close_discharge_daa_ida[t] +
        pv_output[t] - p_curtailed_daa_ida[t] + p_close_curtailed_daa_ida[t] - p_curtailed_idc[t])

    ##### Objective function #####
    @objective(model, Max, 
        sum(idc[t] / 4 * (p_discharge_idc[t] - p_charge_idc[t] + p_close_charge_daa_ida[t] - 
        p_close_discharge_daa_ida[t] + p_close_curtailed_daa_ida[t] - p_curtailed_idc[t]) + 
        market_premium[t] / 4 * p_inject_idc[t] for t in T))

    ##### Solve the model #####
    optimize!(model)

    # Check the results
    if termination_status(model) == MOI.OPTIMAL
        println("Optimal solution found.")
    else
        println("Solver did not find an optimal solution. Termination status: ", termination_status(model))
    end

    # Extract the results
    p_charge_idc_result = [value(p_charge_idc[t]) for t in T]
    p_discharge_idc_result = [value(p_discharge_idc[t]) for t in T]
    p_curtailed_idc_result = [value(p_curtailed_idc[t]) for t in T]
    p_close_charge_daa_ida_result = [value(p_close_charge_daa_ida[t]) for t in T]
    p_close_discharge_daa_ida_result = [value(p_close_discharge_daa_ida[t]) for t in T]
    p_close_curtailed_daa_ida_result = [value(p_close_curtailed_daa_ida[t]) for t in T]
    soc_idc_result = [value(soc[t]) for t in 1:num_time_steps]
    p_inject_idc_result = [value(p_inject_idc[t]) for t in T]

    # Calculate total physical charges/discharges and curtailments
    p_charge_daa_ida_idc = [p_charge_idc_result[t] - p_close_charge_daa_ida_result[t] + p_charge_daa_ida[t] for t in 1:num_time_steps]
    p_discharge_daa_ida_idc = [p_discharge_idc_result[t] - p_close_discharge_daa_ida_result[t] + p_discharge_daa_ida[t] for t in 1:num_time_steps]
    p_curtailed_daa_ida_idc = [p_curtailed_daa_ida[t] - p_close_curtailed_daa_ida_result[t] + p_curtailed_idc_result[t] for t in 1:num_time_steps]

    return idc, p_charge_idc_result, p_discharge_idc_result, p_close_charge_daa_ida_result, p_close_discharge_daa_ida_result, 
           p_curtailed_idc_result, p_close_curtailed_daa_ida_result, p_curtailed_daa_ida_idc, p_charge_daa_ida_idc, 
           p_discharge_daa_ida_idc, soc_idc_result, p_inject_idc_result
end
end # module Scheduler