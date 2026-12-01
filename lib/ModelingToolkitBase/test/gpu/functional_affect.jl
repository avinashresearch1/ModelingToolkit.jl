using CUDA, ModelingToolkitBase, Test
using ModelingToolkitBase: ImperativeAffect, complete, D_nounits as D, t_nounits as t
import SymbolicIndexingInterface as SII

struct DeviceProvider{U, P, T}
    u::U
    p::P
    t::T
end
SII.state_values(provider::DeviceProvider) = provider.u
SII.parameter_values(provider::DeviceProvider) = provider.p
SII.current_time(provider::DeviceProvider) = provider.t

function apply_affect!(affect, u, p, time)
    affect(DeviceProvider(u, p, time))
    return nothing
end

function legacy_affect(modified, observed, ctx, provider)
    return (; x = modified.x + observed.measurement)
end

function affect_with_reader(modified, observed, ctx, provider, observed_at)
    later = observed_at(provider.u, provider.p, provider.t + 1.0f0)
    return (; x = modified.x + later.measurement)
end

@testset verbose = true "Hook-free FunctionalAffect on CUDA" begin
    @test CUDA.functional(true)
    @info "Testing device writeback" device = CUDA.name(CUDA.device())
    CUDA.allowscalar(false)
    @variables x(t)
    @parameters k
    @named sys = System([D(x) ~ -k * x], t, [x], [k])
    sys = complete(sys; split = false, add_initial_parameters = false)
    for (user_affect, expected) in ((legacy_affect, 8.5f0), (affect_with_reader, 9.5f0))
        @testset "$user_affect" begin
            specification = ImperativeAffect(
                user_affect; modified = (; x), observed = (; measurement = k * x + t)
            )
            affect = ModelingToolkitBase.without_parameter_hooks(
                ModelingToolkitBase.compile_functional_affect(specification, sys)
            )
            @test isbits(affect)
            u = CuArray([2.0f0])
            p = CuArray([3.0f0])
            CUDA.@sync @cuda threads = 1 apply_affect!(affect, u, p, 0.5f0)
            @test Array(u) == [expected]
        end
    end
end
