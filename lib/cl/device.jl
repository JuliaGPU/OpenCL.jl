# OpenCL.Device

struct Device <: CLObject
    id::cl_device_id
end

Base.unsafe_convert(::Type{cl_device_id}, d::Device) = d.id

function Base.show(io::IO, d::Device)
    strip_extra_whitespace = r"\s+"
    device_name = replace(d.name, strip_extra_whitespace => " ")
    platform_name = replace(d.platform.name, strip_extra_whitespace => " ")
    ptr_val = convert(UInt, pointer(d))
    ptr_address = "0x$(string(ptr_val, base = 16, pad = Sys.WORD_SIZE>>2))"
    print(io, "OpenCL.Device($device_name on $platform_name @$ptr_address)")
end

@inline function Base.getproperty(d::Device, s::Symbol)
    # simple string properties
    version_re = r"OpenCL (?<major>\d+)\.(?<minor>\d+)(?<vendor>.*)"
    @inline function get_string(prop)
        sz = Ref{Csize_t}()
        clGetDeviceInfo(d, prop, 0, C_NULL, sz)
        chars = Vector{Cchar}(undef, sz[])
        clGetDeviceInfo(d, prop, sz[], chars, C_NULL)
        return GC.@preserve chars unsafe_string(pointer(chars))
    end
    if s === :profile
        return get_string(CL_DEVICE_PROFILE)
    elseif s === :version
        str = get_string(CL_DEVICE_VERSION)
        m = match(version_re, str)
        if m === nothing
            error("Could not parse OpenCL version string: $str")
        end
        return strip(m["vendor"])
    elseif s === :opencl_version
        str = get_string(CL_DEVICE_VERSION)
        m = match(version_re, str)
        if m === nothing
            error("Could not parse OpenCL version string: $str")
        end
        return VersionNumber(parse(Int, m["major"]), parse(Int, m["minor"]))
    elseif s === :driver_version
        return get_string(CL_DRIVER_VERSION)
    elseif s === :name
        return get_string(CL_DEVICE_NAME)
    end

    # scalar values
    @inline function get_scalar(prop, typ)
        scalar = Ref{typ}()
        clGetDeviceInfo(d, prop, sizeof(typ), scalar, C_NULL)
        return Int(scalar[])
    end
    if s === :vendor_id
        return get_scalar(CL_DEVICE_VENDOR_ID, cl_uint)
    elseif s === :max_compute_units
        return get_scalar(CL_DEVICE_MAX_COMPUTE_UNITS, cl_uint)
    elseif s === :max_work_item_dims
        return get_scalar(CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS, cl_uint)
    elseif s === :max_clock_frequency
        return get_scalar(CL_DEVICE_MAX_CLOCK_FREQUENCY, cl_uint)
    elseif s === :address_bits
        return get_scalar(CL_DEVICE_ADDRESS_BITS, cl_uint)
    elseif s === :max_read_image_args
        return get_scalar(CL_DEVICE_MAX_READ_IMAGE_ARGS, cl_uint)
    elseif s === :max_write_image_args
        return get_scalar(CL_DEVICE_MAX_WRITE_IMAGE_ARGS, cl_uint)
    elseif s === :global_mem_size
        return get_scalar(CL_DEVICE_GLOBAL_MEM_SIZE, cl_ulong)
    elseif s === :max_mem_alloc_size
        return get_scalar(CL_DEVICE_MAX_MEM_ALLOC_SIZE, cl_ulong)
    elseif s === :max_const_buffer_size
        return get_scalar(CL_DEVICE_MAX_CONSTANT_BUFFER_SIZE, cl_ulong)
    elseif s === :local_mem_size
        return get_scalar(CL_DEVICE_LOCAL_MEM_SIZE, cl_ulong)
    elseif s === :max_work_group_size
        return get_scalar(CL_DEVICE_MAX_WORK_GROUP_SIZE, Csize_t)
    elseif s === :max_parameter_size
        return get_scalar(CL_DEVICE_MAX_PARAMETER_SIZE, Csize_t)
    elseif s === :profiling_timer_resolution
        return get_scalar(CL_DEVICE_PROFILING_TIMER_RESOLUTION, Csize_t)
    end

    # boolean properties
    @inline function get_bool(prop)
        bool = Ref{cl_bool}()
        clGetDeviceInfo(d, prop, sizeof(cl_bool), bool, C_NULL)
        return bool[] == CL_TRUE
    end
    if s === :has_image_support
        return get_bool(CL_DEVICE_IMAGE_SUPPORT)
    elseif s === :has_local_mem
        return get_bool(CL_DEVICE_LOCAL_MEM_TYPE)
    elseif s === :host_unified_memory
        return get_bool(CL_DEVICE_HOST_UNIFIED_MEMORY)
    elseif s === :available
        return get_bool(CL_DEVICE_AVAILABLE)
    elseif s === :compiler_available
        return get_bool(CL_DEVICE_COMPILER_AVAILABLE)
    elseif s === :non_uniform_work_group_support
        return get_bool(CL_DEVICE_NON_UNIFORM_WORK_GROUP_SUPPORT)
    end

    if s == :extensions
        size = Ref{Csize_t}()
        clGetDeviceInfo(d, CL_DEVICE_EXTENSIONS, 0, C_NULL, size)
        result = Vector{Cchar}(undef, size[])
        clGetDeviceInfo(d, CL_DEVICE_EXTENSIONS, size[], result, C_NULL)
        bs = GC.@preserve result unsafe_string(pointer(result))
        return String[string(s) for s in split(bs)]
    end

    if s == :platform
        result = Ref{cl_platform_id}()
        clGetDeviceInfo(d, CL_DEVICE_PLATFORM, sizeof(cl_platform_id), result, C_NULL)
        return Platform(result[])
    end

    if s == :device_type
        result = Ref{cl_device_type}()
        clGetDeviceInfo(d, CL_DEVICE_TYPE, sizeof(cl_device_type), result, C_NULL)
        result = result[]
        if result == CL_DEVICE_TYPE_GPU
            return :gpu
        elseif result == CL_DEVICE_TYPE_CPU
            return :cpu
        elseif result == CL_DEVICE_TYPE_ACCELERATOR
            return :accelerator
        elseif result == CL_DEVICE_TYPE_CUSTOM
            return :custom
        else
            return :unknown
        end
    end

    # :max_work_item_size should be deprecated from OpenCL.jl
    if s == :max_work_group_sizes || s == :max_work_item_size
        result = Vector{Csize_t}(undef, d.max_work_item_dims)
        clGetDeviceInfo(d, CL_DEVICE_MAX_WORK_GROUP_SIZES, sizeof(result), result, C_NULL)
        return tuple([Int(r) for r in result]...)
    end

    # error handling inspired by rusticl
    # https://gitlab.freedesktop.org/mesa/mesa/-/blob/c4385d6fb0938231114eb3023082cd33788b89b4/src/gallium/frontends/rusticl/api/device.rs#L314-320
    # cl_khr_spirv_queries: the SPIR-V extensions that modules may declare
    if s == :spirv_extensions
        "cl_khr_spirv_queries" in d.extensions || return String[]
        size = Ref{Csize_t}()
        clGetDeviceInfo(d, CL_DEVICE_SPIRV_EXTENSIONS_KHR, 0, C_NULL, size)
        result = Vector{Ptr{Cchar}}(undef, size[] ÷ sizeof(Ptr{Cchar}))
        clGetDeviceInfo(d, CL_DEVICE_SPIRV_EXTENSIONS_KHR, sizeof(result), result, C_NULL)
        return String[unsafe_string(ptr) for ptr in result]
    end

    if s == :sub_group_sizes
        res_size = Ref{Csize_t}()
        err = unchecked_clGetDeviceInfo(d, CL_DEVICE_SUB_GROUP_SIZES_INTEL, C_NULL, C_NULL, res_size)
        if err == CL_SUCCESS && res_size[] > 1
            result = Vector{Csize_t}(undef, res_size[] ÷ sizeof(Csize_t))
            clGetDeviceInfo(d, CL_DEVICE_SUB_GROUP_SIZES_INTEL, sizeof(result), result, C_NULL)
            return tuple([Int(r) for r in result]...)
        else
            return tuple(0, 1)
        end
    end

    if s == :max_image2d_shape
        width  = Ref{Csize_t}()
        height = Ref{Csize_t}()
        clGetDeviceInfo(d, CL_DEVICE_IMAGE2D_MAX_WIDTH, sizeof(Csize_t), width,  C_NULL)
        clGetDeviceInfo(d, CL_DEVICE_IMAGE2D_MAX_HEIGHT, sizeof(Csize_t), height, C_NULL)
        return (width[], height[])
    end

    if s == :max_image3d_shape
        width  = Ref{Csize_t}()
        height = Ref{Csize_t}()
        depth =  Ref{Csize_t}()
        clGetDeviceInfo(d, CL_DEVICE_IMAGE3D_MAX_WIDTH, sizeof(Csize_t), width, C_NULL)
        clGetDeviceInfo(d, CL_DEVICE_IMAGE3D_MAX_HEIGHT, sizeof(Csize_t), height, C_NULL)
        clGetDeviceInfo(d, CL_DEVICE_IMAGE3D_MAX_DEPTH, sizeof(Csize_t), depth, C_NULL)
        return (width[], height[], depth[])
    end

    return getfield(d, s)
end

function Base.propertynames(::Device, private::Bool=false)
    props = (
        # string properties
        :profile, :version, :opencl_version, :driver_version, :name,
        # scalar values
        :vendor_id, :max_compute_units, :max_work_item_dims, :max_clock_frequency,
        :address_bits, :max_read_image_args, :max_write_image_args, :global_mem_size,
        :max_mem_alloc_size, :max_const_buffer_size, :local_mem_size,
        :max_work_group_size, :max_parameter_size, :profiling_timer_resolution,
        # boolean properties
        :has_image_support, :has_local_mem, :host_unified_memory, :available,
        :compiler_available, :non_uniform_work_group_support,
        # other
        :extensions, :spirv_extensions, :platform, :device_type, :max_work_group_sizes, :sub_group_sizes,
        :max_image2d_shape, :max_image3d_shape,
    )
    return private ? (fieldnames(Device)..., props...) : props
end

function queue_properties(d::Device, type=:host)
    result = Ref{cl_command_queue_properties}()
    if type === :host
        clGetDeviceInfo(d, CL_DEVICE_QUEUE_ON_HOST_PROPERTIES,
                        sizeof(cl_command_queue_properties), result, C_NULL)
    elseif type === :device
        clGetDeviceInfo(d, CL_DEVICE_QUEUE_ON_DEVICE_PROPERTIES,
                        sizeof(cl_command_queue_properties), result, C_NULL)
    else
        throw(ArgumentError("Unknown queue type: $type"))
    end
    mask = result[]

    return (;
        out_of_order_exec = mask & CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE != 0,
        profiling = mask & CL_QUEUE_PROFILING_ENABLE != 0
    )
end

function exec_capabilities(d::Device)
    result = Ref{cl_device_exec_capabilities}()
    clGetDeviceInfo(d, CL_DEVICE_EXECUTION_CAPABILITIES,
                    sizeof(cl_device_exec_capabilities), result, C_NULL)
    mask = result[]

    return (;
        native_kernel = mask & CL_EXEC_NATIVE_KERNEL != 0,
    )
end

function single_fp_config(d::Device)
    result = Ref{cl_device_fp_config}()
    clGetDeviceInfo(d, CL_DEVICE_SINGLE_FP_CONFIG, sizeof(cl_device_fp_config), result, C_NULL)
    mask = result[]

    return (;
        denorm = mask & CL_FP_DENORM != 0,
        inf_nan = mask & CL_FP_INF_NAN != 0,
        round_to_nearest = mask & CL_FP_ROUND_TO_NEAREST != 0,
        round_to_zero = mask & CL_FP_ROUND_TO_ZERO != 0,
        round_to_inf = mask & CL_FP_ROUND_TO_INF != 0,
        fma = mask & CL_FP_FMA != 0,
        soft_float = mask & CL_FP_SOFT_FLOAT != 0,
        correctly_rounded_divide_sqrt = mask & CL_FP_CORRECTLY_ROUNDED_DIVIDE_SQRT != 0,
    )
end

usm_supported(d::Device) ="cl_intel_unified_shared_memory" in d.extensions

function usm_capabilities(d::Device)
    usm_supported(d) || throw(ArgumentError("Unified Shared Memory not supported on this device"))

    function check_capability_bits(mask::cl_device_unified_shared_memory_capabilities_intel)
        (;
            access = mask & CL_UNIFIED_SHARED_MEMORY_ACCESS_INTEL != 0,
            atomic_access = mask & CL_UNIFIED_SHARED_MEMORY_ATOMIC_ACCESS_INTEL != 0,
            concurrent_access = mask & CL_UNIFIED_SHARED_MEMORY_CONCURRENT_ACCESS_INTEL != 0,
            concurrent_atomic_access = mask & CL_UNIFIED_SHARED_MEMORY_CONCURRENT_ATOMIC_ACCESS_INTEL != 0,
        )
    end

    host = Ref{cl_device_unified_shared_memory_capabilities_intel}()
    device = Ref{cl_device_unified_shared_memory_capabilities_intel}()
    single_device = Ref{cl_device_unified_shared_memory_capabilities_intel}()
    shared = Ref{cl_device_unified_shared_memory_capabilities_intel}()
    cross_device = Ref{cl_device_unified_shared_memory_capabilities_intel}()

    clGetDeviceInfo(
        d, CL_DEVICE_HOST_MEM_CAPABILITIES_INTEL,
        sizeof(cl_device_unified_shared_memory_capabilities_intel), host, C_NULL
    )
    clGetDeviceInfo(
        d, CL_DEVICE_DEVICE_MEM_CAPABILITIES_INTEL,
        sizeof(cl_device_unified_shared_memory_capabilities_intel), device, C_NULL
    )
    clGetDeviceInfo(
        d, CL_DEVICE_SINGLE_DEVICE_SHARED_MEM_CAPABILITIES_INTEL,
        sizeof(cl_device_unified_shared_memory_capabilities_intel), single_device, C_NULL
    )
    clGetDeviceInfo(
        d, CL_DEVICE_SHARED_SYSTEM_MEM_CAPABILITIES_INTEL,
        sizeof(cl_device_unified_shared_memory_capabilities_intel), shared, C_NULL
    )
    clGetDeviceInfo(
        d, CL_DEVICE_CROSS_DEVICE_SHARED_MEM_CAPABILITIES_INTEL,
        sizeof(cl_device_unified_shared_memory_capabilities_intel), cross_device, C_NULL
    )

    return (;
        host = check_capability_bits(host[]),
        device = check_capability_bits(device[]),
        single_device = check_capability_bits(single_device[]),
        shared = check_capability_bits(shared[]),
        cross_device = check_capability_bits(cross_device[]),
    )
end

function svm_capabilities(d::Device)
    result = Ref{cl_device_svm_capabilities}()
    clGetDeviceInfo(d, CL_DEVICE_SVM_CAPABILITIES,
                    sizeof(cl_device_svm_capabilities), result, C_NULL)
    mask = result[]

    return (;
        coarse_grain_buffer = mask & CL_DEVICE_SVM_COARSE_GRAIN_BUFFER != 0,
        fine_grain_buffer = mask & CL_DEVICE_SVM_FINE_GRAIN_BUFFER != 0,
        fine_grain_system = mask & CL_DEVICE_SVM_FINE_GRAIN_SYSTEM != 0,
    )
end

bda_supported(d::Device) = "cl_ext_buffer_device_address" in d.extensions

"""
    device_uuid_supported(d::Device)

Whether the device supports the `cl_khr_device_uuid` extension, making [`uuid`](@ref) and
[`driver_uuid`](@ref) available.
"""
device_uuid_supported(d::Device) = "cl_khr_device_uuid" in d.extensions

"""
    uuid(d::Device)

Return the universally unique identifier of the device as a `Base.UUID`, or `missing` if
the device does not support the `cl_khr_device_uuid` extension.
"""
function uuid(d::Device)
    device_uuid_supported(d) || return missing

    bytes = Vector{UInt8}(undef, CL_UUID_SIZE_KHR)
    clGetDeviceInfo(d, CL_DEVICE_UUID_KHR, sizeof(bytes), bytes, C_NULL)
    return Base.UUID(ntoh(only(reinterpret(UInt128, bytes))))
end

"""
    driver_uuid(d::Device)

Return the universally unique identifier of the driver backing the device as a
`Base.UUID`, or `missing` if the device does not support the `cl_khr_device_uuid`
extension. Devices using the same driver report the same driver UUID.
"""
function driver_uuid(d::Device)
    device_uuid_supported(d) || return missing

    bytes = Vector{UInt8}(undef, CL_UUID_SIZE_KHR)
    clGetDeviceInfo(d, CL_DRIVER_UUID_KHR, sizeof(bytes), bytes, C_NULL)
    return Base.UUID(ntoh(only(reinterpret(UInt128, bytes))))
end

"""
    pci_bus_info_supported(d::Device)

Whether the device supports the `cl_khr_pci_bus_info` extension, making
[`pci_bus_info`](@ref) available.
"""
pci_bus_info_supported(d::Device) = "cl_khr_pci_bus_info" in d.extensions

"""
    pci_bus_info(d::Device)

Return the PCI address of the device as a named tuple `(; domain, bus, device, func)`, or
`missing` if the device does not support the `cl_khr_pci_bus_info` extension.
"""
function pci_bus_info(d::Device)
    pci_bus_info_supported(d) || return missing

    info = Ref{cl_device_pci_bus_info_khr}()
    clGetDeviceInfo(d, CL_DEVICE_PCI_BUS_INFO_KHR, sizeof(cl_device_pci_bus_info_khr), info, C_NULL)
    return (; domain = info[].pci_domain, bus = info[].pci_bus,
              device = info[].pci_device, func = info[].pci_function)
end

function cl_device_type(dtype::Symbol)
    if dtype == :all
        cl_dtype = CL_DEVICE_TYPE_ALL
    elseif dtype == :cpu
        cl_dtype = CL_DEVICE_TYPE_CPU
    elseif dtype == :gpu
        cl_dtype = CL_DEVICE_TYPE_GPU
    elseif dtype == :accelerator
        cl_dtype = CL_DEVICE_TYPE_ACCELERATOR
    elseif dtype == :custom
        cl_dtype = CL_DEVICE_TYPE_CUSTOM
    elseif dtype == :default
        cl_dtype = CL_DEVICE_TYPE_DEFAULT
    else
        throw(ArgumentError("Unknown device type: $dtype"))
    end
    return cl_dtype
end

# sub-groups are an extension before OpenCL 3.0, and an optional core feature since, which
# devices without it report with a maximum of 0 sub-groups
function sub_groups_supported(d::Device)
    ("cl_khr_subgroups" in d.extensions || "cl_intel_subgroups" in d.extensions) && return true
    d.opencl_version >= v"3.0" || return false
    num = Ref{cl_uint}(0)
    err = unchecked_clGetDeviceInfo(d, CL_DEVICE_MAX_NUM_SUB_GROUPS, sizeof(cl_uint), num, C_NULL)
    return err == CL_SUCCESS && num[] > 0
end
function sub_group_size(d::Device)
    sub_groups_supported(d) || return 0
    if "cl_amd_device_attribute_query" in d.extensions
        scalar = Ref{cl_uint}()
        clGetDeviceInfo(d, CL_DEVICE_WAVEFRONT_WIDTH_AMD, sizeof(cl_uint), scalar, C_NULL)
        return Int(scalar[])
    elseif "cl_nv_device_attribute_query" in d.extensions
        scalar = Ref{cl_uint}()
        clGetDeviceInfo(d, CL_DEVICE_WARP_SIZE_NV, sizeof(cl_uint), scalar, C_NULL)
        return Int(scalar[])
    else
        sg_sizes = d.sub_group_sizes
        return if length(sg_sizes) == 1
            Int(only(sg_sizes))
        elseif 32 in sg_sizes
            32
        elseif 64 in sg_sizes
            64
        elseif 16 in sg_sizes
            16
        else
            Int(first(sg_sizes))
        end
    end
end
function sub_group_shuffle_supported_types(d::Device)
    if "cl_khr_subgroup_shuffle" in d.extensions
        res = [Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64, Float32]
        "cl_khr_fp16" in d.extensions && push!(res, Float16)
        "cl_khr_fp64" in d.extensions && push!(res, Float64)
        res
    else
        DataType[]
    end
end
