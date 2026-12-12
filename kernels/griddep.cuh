// Dependent launches (programmatic dependent launch, compute capability 9.0 on): markers a kernel puts where it
// starts to need the kernel before it. They are PTX comments here, so the PTX written for older GPUs (sm_75,
// sm_80) is unchanged; on a GPU that takes dependent launches the library (src/driver.rs, dependent_ptx) makes
// them griddepcontrol.wait and griddepcontrol.launch_dependents and launches the kernels that wait with
// CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION, so that a kernel's launch and the start of its blocks
// overlap the end of the kernel before it. Kernels without the markers launch as before.
//
// grid_start(): the first step of a kernel that is launched so. It waits for the kernel before it (all of it done
// and its writes visible), then lets the kernel after it start launching (which it does once every block of this
// one has got here). It comes before the kernel reads or writes any memory: nothing else of the kernel overlaps
// the one before it. The "memory" clobber keeps the compiler from moving loads or stores above it.

#pragma once

#define grid_start()                                                                                \
    do {                                                                                            \
        asm volatile("// tens:griddepcontrol.wait" ::: "memory");                                   \
        asm volatile("// tens:griddepcontrol.launch_dependents" ::: "memory");                      \
    } while (0)
