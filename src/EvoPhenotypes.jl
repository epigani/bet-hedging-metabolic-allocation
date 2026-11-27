module EvoPhenotypes

using Reexport
using Random, Statistics, LinearAlgebra, Distributions, Roots
using CSV, DataFrames
using DrWatson

# 1. Includi i file (questo definisce i moduli interni)
include("Parameters.jl")
include("Physiology.jl")
include("Environment.jl")
include("Evolution.jl")
include("Dynamics.jl")

# 2. Esporta i moduli (così diventano accessibili quando usi il pacchetto)
@reexport using .Parameters
@reexport using .Physiology
@reexport using .Environment
@reexport using .Evolution
@reexport using .Dynamics

end