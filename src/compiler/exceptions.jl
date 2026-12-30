# support for device-side exceptions

## exception type

"""
    KernelException

An exception thrown during kernel execution on `dev`, detected when synchronizing
(`cl.finish`, a blocking copy, `Array(x)`, ...).

`work_item` is the local id of the work-item that threw, and `work_group` the id of its
work-group (both 1-based). How much is known about the exception depends on the debug level
the kernel was compiled with (the session's `-g` level, or `@opencl debug_level=`):

- `0`: only that an exception was thrown, and by which work-item;
- `1`: additionally its type `name` and `reason`, and a device-side `backtrace` as
  `(function, file, line)` tuples. If the kernel can throw the same exception in several
  places, the backtrace ends with `multiple call sites`, and showing the exception lists up
  to four of them;
- `2`: additionally which of those places it was, which can make kernels slower.

`site` has the same details as reported by GPUCompiler, or is `nothing` if not known.
`dev` identifies the device whose mailbox reported the exception.
Fields that were not recorded are empty strings, empty vectors, or all-zero tuples.
"""
struct KernelException <: Exception
    dev::cl.Device
    name::String
    reason::String
    work_item::NTuple{3, Int}
    work_group::NTuple{3, Int}
    backtrace::Vector{Tuple{String, String, Int}}   # (function, file, line) per frame
    site::Union{Nothing, GPUCompiler.ExceptionSite}
end

function KernelException(dev::cl.Device, site::Union{Nothing, GPUCompiler.ExceptionSite},
                         work_item::NTuple{3, Int}, work_group::NTuple{3, Int})
    site === nothing && return KernelException(dev, "", "", work_item, work_group,
                                               Tuple{String, String, Int}[], nothing)
    backtrace = Tuple{String, String, Int}[(frame.func, frame.file, frame.line)
                                           for frame in site.frames]
    return KernelException(dev, site.name, site.reason, work_item, work_group, backtrace,
                           site)
end

# Positions are 1-based, so zero coordinates indicate that no position was recorded.
function Base.showerror(io::IO, err::KernelException)
    name = isempty(err.name) ? "exception" : err.name
    article = first(uppercase(name)) in ('A', 'E', 'I', 'O', 'U') ? "An" : "A"
    print(io, "KernelException: $article $name was thrown")
    if err.work_item != (0, 0, 0)
        work_item = join(err.work_item, '×')
        work_group = join(err.work_group, '×')
        print(io, " by work-item $work_item in work-group $work_group")
    end
    print(io, " on device ", err.dev.name)
    isempty(err.reason) || print(io, ": ", err.reason)
    if err.site === nothing
        print(io, "\nFor more details, run Julia with `-g1`, or launch the kernel with `@opencl debug_level=1`")
        return
    end
    GPUCompiler.show_backtrace(io, err.site)
    # throw sites only have an id of their own at level 2
    isempty(err.site.callers) ||
        print(io, "\nTo tell these apart, run Julia with `-g2`, or launch the kernel with `@opencl debug_level=2`")
    return
end


## exception mailbox

# One mailbox per (context, device), shared by its queues. Track submissions so host
# access, including mapping coarse-grained memory, waits for every possible writer.
mutable struct ExceptionMailbox
    # the host-accessible memory backing the mailbox, or `nothing` when the context's
    # devices don't support any (in which case kernels get a zero address)
    const mem::Union{Nothing, cl.AbstractMemory}
    const address::UInt64
    # whether host access requires mapping the memory (coarse-grained SVM, buffers), which
    # happens on a queue of its own: mapping on a queue that is being synchronized would
    # also wait for work that other tasks submitted to it since.
    const mapped::Bool
    const queue::Union{Nothing, cl.CmdQueue}
    # serialize launches and checks for this mailbox
    const lock::ReentrantLock
    # queues that have launched kernels since the mailbox was last checked on them
    const pending::Set{cl.CmdQueue}
    # the tables of throw sites of the kernels launched since then, which the id that a
    # kernel records indexes (see `exception_sites_id`)
    const exception_sites::Vector{Vector{GPUCompiler.ExceptionSite}}
    const exception_sites_ids::IdDict{Vector{GPUCompiler.ExceptionSite}, UInt32}
    # counts launches, under the lock after submission, so that checks can tell whether
    # kernels were launched while they waited
    Base.@atomic launch_id::UInt64
end

function ExceptionMailbox(mem, address, mapped, queue)
    return ExceptionMailbox(mem, address, mapped, queue, ReentrantLock(), Set{cl.CmdQueue}(),
                            Vector{GPUCompiler.ExceptionSite}[],
                            IdDict{Vector{GPUCompiler.ExceptionSite}, UInt32}(), UInt64(0))
end

# Device-scoped atomics cannot protect a mailbox shared by different devices. These strong
# references retain contexts and backing allocations for the lifetime of the process.
const exception_mailboxes = Dict{Tuple{cl.Context, cl.Device}, ExceptionMailbox}()
const exception_mailboxes_lock = ReentrantLock()

# the kinds of memory a mailbox can live in, in order of preference: memory the host can
# access directly comes first, memory that needs mapping around every host access last.
const exception_mailbox_backends = (:usm, :svm_fine, :svm_coarse, :buffer)

# allocate a mailbox in memory all devices in the context can reach by pointer, trying the
# given backends in order.
function allocate_exception_mailbox(ctx::cl.Context; backends=exception_mailbox_backends)
    devs = ctx.devices
    sz = sizeof(ExceptionInfo_st)
    mem, mapped = cl.context!(ctx) do
        for backend in backends
            if backend === :usm
                if all(dev -> cl.usm_supported(dev) && cl.usm_capabilities(dev).host.access, devs)
                    return cl.host_alloc(sz), false
                end
            elseif backend === :svm_fine
                if all(dev -> cl.svm_capabilities(dev).fine_grain_buffer, devs)
                    return cl.svm_alloc(sz; fine_grained=true), false
                end
            elseif backend === :svm_coarse
                if all(dev -> cl.svm_capabilities(dev).coarse_grain_buffer, devs)
                    return cl.svm_alloc(sz), true
                end
            elseif backend === :buffer
                if all(cl.bda_supported, devs)
                    return cl.Buffer(sz; host_accessible=true, device_private_address=true), true
                end
            else
                throw(ArgumentError("Unknown exception mailbox backend $backend"))
            end
        end
        return nothing, false
    end

    if mem === nothing
        @warn """Device-side exceptions cannot be reported on $(join(map(dev -> dev.name, devs), ", ")): \
                 the device does not support any host-accessible memory to put the exception mailbox in.
                 Kernels that throw will complete silently."""
        return ExceptionMailbox(nothing, UInt64(0), false, nothing)
    end

    queue = mapped ? cl.context!(cl.CmdQueue, ctx) : nothing
    mailbox = ExceptionMailbox(mem, UInt64(UInt(pointer(mem))), mapped, queue)
    with_exception_mailbox(mailbox) do ptr
        unsafe_store!(ptr, ExceptionInfo_st())
    end
    return mailbox
end

# run `f` with a host pointer to the mailbox, mapping its memory as needed
function with_exception_mailbox(f, mailbox::ExceptionMailbox)
    sz = sizeof(ExceptionInfo_st)
    mem = mailbox.mem
    queue = mailbox.queue
    if mem isa cl.Buffer
        ptr, _ = cl.enqueue_map(mem, sz, :rw; queue, blocking=true)
        try
            return f(convert(Ptr{ExceptionInfo_st}, ptr))
        finally
            cl.enqueue_unmap(mem, ptr; queue)
            # A later launch may use another queue, so complete the unmap before releasing
            # the mailbox lock.
            cl.clFinish(queue)
        end
    end
    ptr = convert(Ptr{ExceptionInfo_st}, mem)
    mailbox.mapped || return f(ptr)
    clptr = convert(CLPtr{Cvoid}, mem)
    cl.enqueue_svm_map(clptr, sz, :rw; queue, blocking=true)
    try
        return f(ptr)
    finally
        cl.enqueue_svm_unmap(clptr; queue)
        # A later launch may use another queue, so complete the unmap before releasing
        # the mailbox lock.
        cl.clFinish(queue)
    end
end

# `(x, t...)`, without splatting
@inline @generated prepend(x, t::Tuple) = :((x, $((:(t[$i]) for i in 1:fieldcount(t))...)))

# Launch while holding the mailbox lock, so a concurrent synchronization cannot finish the
# queue between enqueue and recording it as pending (or map the mailbox during submission).
# Keep this in an ordinary function: the generated `AbstractKernel` call cannot contain a
# closure or `do` block on Julia 1.13.
function launch_with_exception_mailbox(kernel::cl.Kernel, args::Tuple;
                                       indirect_memory::Vector{cl.AbstractMemory},
                                       rng_state::Bool,
                                       exception_sites::Vector{GPUCompiler.ExceptionSite},
                                       kwargs...)
    mailbox, queue = current_exception_mailbox()
    Base.@lock mailbox.lock begin
        state = next_kernel_state(mailbox, indirect_memory, rng_state, exception_sites)
        result = cl.call(kernel, prepend(state, args); indirect_memory, rng_state, kwargs...)
        # only publish the launch once it has been submitted, so that `check_exceptions`
        # can tell whether kernels have been submitted while it waited without the lock
        publish_launch(mailbox, queue)
        return result
    end
end

# the parts of the launch that don't depend on the arguments, kept out of the function above,
# which is compiled for every kernel signature

@noinline function current_exception_mailbox()
    ctx, dev, queue = cl.context(), cl.device(), cl.queue()
    mailbox = Base.@lock exception_mailboxes_lock begin
        get!(exception_mailboxes, (ctx, dev)) do
            allocate_exception_mailbox(ctx)
        end
    end
    return mailbox, queue
end

@noinline function next_kernel_state(mailbox::ExceptionMailbox,
                                     indirect_memory::Vector{cl.AbstractMemory},
                                     rng_state::Bool,
                                     exception_sites::Vector{GPUCompiler.ExceptionSite})
    mailbox.mem === nothing || push!(indirect_memory, mailbox.mem)
    return KernelState(rng_state ? Base.rand(UInt32) : UInt32(0), mailbox.address,
                       exception_sites_id(mailbox, exception_sites))
end

# Number the kernel's table of throw sites, for the host to look up the site that the
# kernel records. Kernels can't be identified otherwise: the mailbox is checked once its
# queues have completed, not after every launch. The numbering is reset on every check, so it
# only covers the kernels launched since. Called with the mailbox lock held.
function exception_sites_id(mailbox::ExceptionMailbox,
                            exception_sites::Vector{GPUCompiler.ExceptionSite})
    (mailbox.mem === nothing || isempty(exception_sites)) && return UInt32(0)
    return get!(mailbox.exception_sites_ids, exception_sites) do
        push!(mailbox.exception_sites, exception_sites)
        length(mailbox.exception_sites) % UInt32
    end
end

@noinline function publish_launch(mailbox::ExceptionMailbox, queue::cl.CmdQueue)
    Base.@atomic mailbox.launch_id += UInt64(1)
    if mailbox.mem !== nothing
        push!(mailbox.pending, queue)
    end
    return
end

"""
    check_exceptions(queue::cl.CmdQueue)

Synchronize `queue` and every other queue recorded against its device's mailbox, then check
whether a kernel threw an exception and, if so, rethrow it host-side as a
[`KernelException`](@ref).

The exception mailbox is shared by queues targeting the same device in a context, so this
may wait for and surface an exception from another queue on that device.
"""
function check_exceptions(queue::cl.CmdQueue; rethrow::Bool=true)
    # Finalizers cannot yield while waiting for a contended Julia lock. Wait for the queue
    # without touching mailbox bookkeeping; an ordinary check will wait again and consume
    # the report. This also keeps finalizers independent of task-local state.
    if !rethrow
        cl.wait_idle(queue; cancellable=false)
        return
    end

    mailbox = Base.@lock exception_mailboxes_lock begin
        get(exception_mailboxes, (queue.context, queue.device), nothing)
    end

    # Wait before taking the mailbox lock, so that other tasks can keep launching kernels.
    launch_id = mailbox === nothing ? nothing : Base.@atomic mailbox.launch_id
    cl.wait_idle(queue)
    mailbox === nothing && return

    Base.@lock mailbox.lock begin
        isempty(mailbox.pending) && return

        # The mailbox cannot be mapped or read while another queue may still access it.
        # Wait for all queues that launched with its address, which only excludes this
        # queue if nothing was launched since waiting for it above; the launch-side lock
        # prevents a new enqueue from appearing between this loop and the reset below.
        for pending in mailbox.pending
            pending == queue && (Base.@atomic mailbox.launch_id) == launch_id && continue
            cl.wait_idle(pending)
        end

        exc = with_exception_mailbox(mailbox) do ptr
            status_ptr = convert(Ptr{Int32}, ptr)
            unsafe_load(status_ptr) == 0 && return nothing
            info = unsafe_load(ptr)
            # clear the record so the mailbox is reusable (and other queues checking it
            # don't re-report the exception)
            unsafe_store!(ptr, ExceptionInfo_st())
            KernelException(queue.device, reported_site(mailbox, info),
                            ntuple(d -> Int(info.work_item[d]), 3),
                            ntuple(d -> Int(info.work_group[d]), 3))
        end
        empty!(mailbox.pending)
        empty!(mailbox.exception_sites)
        empty!(mailbox.exception_sites_ids)
        exc === nothing || throw(exc)
    end
    return
end

# the throw site that `info` records, if known
function reported_site(mailbox::ExceptionMailbox, info::ExceptionInfo_st)
    1 <= info.sites <= length(mailbox.exception_sites) || return nothing
    sites = mailbox.exception_sites[info.sites]
    1 <= info.site <= length(sites) || return nothing
    return sites[info.site]
end
