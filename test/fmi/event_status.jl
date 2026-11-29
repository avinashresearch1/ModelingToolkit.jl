using Test, ModelingToolkit, FMI

const MTKFMIExt = Base.get_extension(ModelingToolkit, :MTKFMIExt)

fmi2_event_error(::FMI.fmi2Component, ::Ptr{FMI.fmi2EventInfo}) = FMI.fmi2StatusError

function fmi3_event_error(
        ::FMI.fmi3Instance, ::Ptr{FMI.fmi3Boolean}, ::Ptr{FMI.fmi3Boolean},
        ::Ptr{FMI.fmi3Boolean}, ::Ptr{FMI.fmi3Boolean}, ::Ptr{FMI.fmi3Boolean},
        ::Ptr{FMI.fmi3Float64}
    )
    return FMI.fmi3StatusError
end

@testset "Initial discrete-state update reports FMI status" begin
    @testset "FMI 2" begin
        fmu = FMI.loadFMU(joinpath(@__DIR__, "fmus", "SimpleAdder.fmu"); type = :ME)
        try
            fmu.cNewDiscreteStates = @cfunction(
                fmi2_event_error, FMI.fmi2Status, (FMI.fmi2Component, Ptr{FMI.fmi2EventInfo})
            )
            refs = FMI.fmi2ValueReference[]
            wrapper = MTKFMIExt.FMI2InstanceWrapper(fmu, refs, refs, refs, refs, refs, 1.0e-6)
            @test_throws "FMU Error in fmi2NewDiscreteStates!: status $(FMI.fmi2StatusError)" MTKFMIExt.get_instance_ME!(
                wrapper, Float64[], Float64[], 0.0
            )
            @test wrapper.instance === nothing
            @test isempty(fmu.components)
        finally
            FMI.unloadFMU(fmu)
        end
    end

    @testset "FMI 3" begin
        fmu = FMI.loadFMU(joinpath(@__DIR__, "fmus", "StateSpace.fmu"); type = :ME)
        try
            fmu.cUpdateDiscreteStates = @cfunction(
                fmi3_event_error, FMI.fmi3Status,
                (
                    FMI.fmi3Instance, Ptr{FMI.fmi3Boolean}, Ptr{FMI.fmi3Boolean},
                    Ptr{FMI.fmi3Boolean}, Ptr{FMI.fmi3Boolean}, Ptr{FMI.fmi3Boolean},
                    Ptr{FMI.fmi3Float64},
                )
            )
            refs = FMI.fmi3ValueReference[]
            wrapper = MTKFMIExt.FMI3InstanceWrapper(fmu, refs, refs, refs, refs, refs)
            @test_throws "FMU Error in fmi3UpdateDiscreteStates: status $(FMI.fmi3StatusError)" MTKFMIExt.get_instance_ME!(
                wrapper, Float64[], Float64[], 0.0
            )
            @test wrapper.instance === nothing
            @test isempty(fmu.instances)
        finally
            FMI.unloadFMU(fmu)
        end
    end
end
