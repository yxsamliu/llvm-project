// REQUIRES: amdgpu-registered-target, x86-registered-target

// RUN: split-file %s %t
// RUN: %clang -fsyntax-only --target=x86_64-unknown-linux-gnu --rocm-path=%t/sdk -nogpulib %t/kernel.hip %t/plain.cpp
// RUN: %clang -fsyntax-only --target=x86_64-unknown-linux-gnu --rocm-path=%t/sdk -nogpulib --hip-link %t/plain.cpp
// RUN: %clang -### -fsyntax-only --target=x86_64-unknown-linux-gnu --rocm-path=%t/sdk -nogpulib %t/kernel.hip 2>&1 | FileCheck %s
// RUN: %clang -### -fsyntax-only --target=x86_64-unknown-linux-gnu --rocm-path=%t/sdk -nogpuinc -nogpulib %t/kernel.hip 2>&1 | FileCheck %s --check-prefix=NO-HIPCCL --implicit-check-not='"-idirafter" "{{[^"]*[/\\]+hipccl}}"'

// RUN: %clang -fsyntax-only --target=x86_64-unknown-linux-gnu \
// RUN:   --rocm-path=%t/sdk -nogpulib --hipstdpar \
// RUN:   --hipstdpar-path=%t/hipstdpar --hipstdpar-thrust-path=%t/hipstdpar \
// RUN:   --hipstdpar-prim-path=%t/hipstdpar -DEXPECTED_THRUST=2 %t/hipstdpar.cpp
// RUN: %clang -### -fsyntax-only --target=x86_64-unknown-linux-gnu \
// RUN:   --rocm-path=%t/sdk -nogpulib --hipstdpar \
// RUN:   --hipstdpar-path=%t/hipstdpar "--hipstdpar-thrust-path=%t/sdk%{fs-sep}include%{fs-sep}hipccl" \
// RUN:   --hipstdpar-prim-path=%t/hipstdpar %t/hipstdpar.cpp 2>&1 | \
// RUN:   FileCheck %s --check-prefix=HIPCCL-ONCE --implicit-check-not='"-idirafter" "{{[^"]*[/\\]+hipccl}}"'

// NOTE: Do not autogenerate. These checks verify SDK search-path order and
// multiplicity in the frontend jobs.
// CHECK-COUNT-2: "-idirafter" "[[INC:[^"]*[/\\]+sdk[/\\]+include]]" {{.*}}"-idirafter" "[[INC]]{{[/\\]+}}hipccl"
// NO-HIPCCL-COUNT-2: "-cc1"
// HIPCCL-ONCE-COUNT-2: "-idirafter" "{{[^"]*[/\\]+hipccl}}"

//--- kernel.hip
#include <cuda/std/atomic>
#include <thrust/version.h>

#ifndef EXPECTED_THRUST
#define EXPECTED_THRUST 1
#endif

static_assert(HIPCCL_ATOMIC == 1 && HIPCCL_THRUST == EXPECTED_THRUST);

//--- hipstdpar.cpp
#include "kernel.hip"

//--- plain.cpp
#include <hip-sdk-include-path-marker.h>
#if __has_include(<hipccl-include-path-marker.h>)
#error HIPCCL headers must be limited to HIP inputs
#endif

//--- sdk/include/hip-sdk-include-path-marker.h
// Confirm that existing HIP SDK paths are still available.

//--- sdk/include/hipccl/hipccl-include-path-marker.h
// Marker for checking visibility from an ordinary C++ input.

//--- sdk/include/hipccl/cuda/std/atomic
#include <cuda/std/detail/__config>

//--- sdk/include/hipccl/cuda/std/detail/__config
#define HIPCCL_ATOMIC 1

//--- sdk/include/hipccl/thrust/version.h
#define HIPCCL_THRUST 1

//--- hipstdpar/hipstdpar_lib.hpp
// Mock HIPStdPar forwarding header.

//--- hipstdpar/thrust/version.h
#define HIPCCL_THRUST 2

//--- hipstdpar/rocprim/rocprim.hpp
// Mock rocPRIM header.
