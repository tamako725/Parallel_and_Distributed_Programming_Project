/*
 * Import-only compatibility shim for the single-GPU VGGT deployment.
 *
 * The S4000 image bundles MCCL 2.1.3, while torch_musa 2.9.1.post1
 * references newer distributed-only entry points. VGGT inference uses one
 * GPU and never calls MCCL. These symbols allow the dynamic loader to import
 * torch_musa without replacing the vendor MCCL library.
 *
 * Every stub returns an error deliberately. Do not use this shim for
 * distributed or multi-GPU workloads.
 */
#define UNSUPPORTED(name) int name(void) { return -1; }

UNSUPPORTED(mcclAllToAllv)
UNSUPPORTED(mcclAlltoAll)
UNSUPPORTED(mcclCommDeregister)
UNSUPPORTED(mcclCommInitRankConfig)
UNSUPPORTED(mcclCommRegister)
UNSUPPORTED(mcclCommWindowDeregister)
UNSUPPORTED(mcclCommWindowRegister)
UNSUPPORTED(mcclGroupSimulateEnd)
UNSUPPORTED(mcclMemAlloc)
UNSUPPORTED(mcclMemFree)
