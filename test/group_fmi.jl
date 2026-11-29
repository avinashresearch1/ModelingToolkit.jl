include("shared/mtktestset.jl")

@safetestset "FMI Extension Test" include("fmi/fmi.jl")
@safetestset "FMI Model Exchange initialization status" include("fmi/event_status.jl")
