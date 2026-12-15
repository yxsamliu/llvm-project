; NOTE: Do not autogenerate. Check the load group boundaries only.
; RUN: opt -passes=slp-vectorizer -S %s | FileCheck %s

; The first byte's PHI is last. Pack the loads in address order so each
; group fits in one VGPR when the loads are widened.
;
; CHECK-LABEL: define amdgpu_kernel void @pack_load_phi(
; CHECK:       load <4 x i8>, ptr addrspace(1) %src0, align 1
; CHECK:       load <4 x i8>, ptr addrspace(1) %src4, align 1
; CHECK:       load <4 x i8>, ptr addrspace(1) %src8, align 1
; CHECK:       load <4 x i8>, ptr addrspace(1) %src12, align 1
; CHECK:       store <16 x i8> {{.*}}, ptr addrspace(3) %dst, align 16

target triple = "amdgpu12.50-amd-amdhsa"

define amdgpu_kernel void @pack_load_phi(ptr addrspace(1) %src, ptr addrspace(3) %dst) {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %active = icmp ult i32 %tid, 16
  br i1 %active, label %read, label %merge

read:
  %src0 = getelementptr inbounds i8, ptr addrspace(1) %src, i64 0
  %x0 = load i8, ptr addrspace(1) %src0, align 1
  %src1 = getelementptr inbounds i8, ptr addrspace(1) %src, i64 1
  %x1 = load i8, ptr addrspace(1) %src1, align 1
  %src2 = getelementptr inbounds i8, ptr addrspace(1) %src, i64 2
  %x2 = load i8, ptr addrspace(1) %src2, align 1
  %src3 = getelementptr inbounds i8, ptr addrspace(1) %src, i64 3
  %x3 = load i8, ptr addrspace(1) %src3, align 1
  %src4 = getelementptr inbounds i8, ptr addrspace(1) %src, i64 4
  %x4 = load i8, ptr addrspace(1) %src4, align 1
  %src5 = getelementptr inbounds i8, ptr addrspace(1) %src, i64 5
  %x5 = load i8, ptr addrspace(1) %src5, align 1
  %src6 = getelementptr inbounds i8, ptr addrspace(1) %src, i64 6
  %x6 = load i8, ptr addrspace(1) %src6, align 1
  %src7 = getelementptr inbounds i8, ptr addrspace(1) %src, i64 7
  %x7 = load i8, ptr addrspace(1) %src7, align 1
  %src8 = getelementptr inbounds i8, ptr addrspace(1) %src, i64 8
  %x8 = load i8, ptr addrspace(1) %src8, align 1
  %src9 = getelementptr inbounds i8, ptr addrspace(1) %src, i64 9
  %x9 = load i8, ptr addrspace(1) %src9, align 1
  %src10 = getelementptr inbounds i8, ptr addrspace(1) %src, i64 10
  %x10 = load i8, ptr addrspace(1) %src10, align 1
  %src11 = getelementptr inbounds i8, ptr addrspace(1) %src, i64 11
  %x11 = load i8, ptr addrspace(1) %src11, align 1
  %src12 = getelementptr inbounds i8, ptr addrspace(1) %src, i64 12
  %x12 = load i8, ptr addrspace(1) %src12, align 1
  %src13 = getelementptr inbounds i8, ptr addrspace(1) %src, i64 13
  %x13 = load i8, ptr addrspace(1) %src13, align 1
  %src14 = getelementptr inbounds i8, ptr addrspace(1) %src, i64 14
  %x14 = load i8, ptr addrspace(1) %src14, align 1
  %src15 = getelementptr inbounds i8, ptr addrspace(1) %src, i64 15
  %x15 = load i8, ptr addrspace(1) %src15, align 1
  br label %merge

merge:
  %p1 = phi i8 [ 0, %entry ], [ %x1, %read ]
  %p2 = phi i8 [ 0, %entry ], [ %x2, %read ]
  %p3 = phi i8 [ 0, %entry ], [ %x3, %read ]
  %p4 = phi i8 [ 0, %entry ], [ %x4, %read ]
  %p5 = phi i8 [ 0, %entry ], [ %x5, %read ]
  %p6 = phi i8 [ 0, %entry ], [ %x6, %read ]
  %p7 = phi i8 [ 0, %entry ], [ %x7, %read ]
  %p8 = phi i8 [ 0, %entry ], [ %x8, %read ]
  %p9 = phi i8 [ 0, %entry ], [ %x9, %read ]
  %p10 = phi i8 [ 0, %entry ], [ %x10, %read ]
  %p11 = phi i8 [ 0, %entry ], [ %x11, %read ]
  %p12 = phi i8 [ 0, %entry ], [ %x12, %read ]
  %p13 = phi i8 [ 0, %entry ], [ %x13, %read ]
  %p14 = phi i8 [ 0, %entry ], [ %x14, %read ]
  %p15 = phi i8 [ 0, %entry ], [ %x15, %read ]
  %p0 = phi i8 [ 0, %entry ], [ %x0, %read ]
  %v0 = insertelement <16 x i8> poison, i8 %p0, i32 0
  %v1 = insertelement <16 x i8> %v0, i8 %p1, i32 1
  %v2 = insertelement <16 x i8> %v1, i8 %p2, i32 2
  %v3 = insertelement <16 x i8> %v2, i8 %p3, i32 3
  %v4 = insertelement <16 x i8> %v3, i8 %p4, i32 4
  %v5 = insertelement <16 x i8> %v4, i8 %p5, i32 5
  %v6 = insertelement <16 x i8> %v5, i8 %p6, i32 6
  %v7 = insertelement <16 x i8> %v6, i8 %p7, i32 7
  %v8 = insertelement <16 x i8> %v7, i8 %p8, i32 8
  %v9 = insertelement <16 x i8> %v8, i8 %p9, i32 9
  %v10 = insertelement <16 x i8> %v9, i8 %p10, i32 10
  %v11 = insertelement <16 x i8> %v10, i8 %p11, i32 11
  %v12 = insertelement <16 x i8> %v11, i8 %p12, i32 12
  %v13 = insertelement <16 x i8> %v12, i8 %p13, i32 13
  %v14 = insertelement <16 x i8> %v13, i8 %p14, i32 14
  %v15 = insertelement <16 x i8> %v14, i8 %p15, i32 15
  store <16 x i8> %v15, ptr addrspace(3) %dst, align 16
  ret void
}

; Two halfword loads fit in each VGPR.
; CHECK-LABEL: define amdgpu_kernel void @pack_halfword_phi(
; CHECK:       load <2 x i16>, ptr addrspace(1) %src0, align 2
; CHECK:       load <2 x i16>, ptr addrspace(1) %src2, align 2
; CHECK:       load <2 x i16>, ptr addrspace(1) %src4, align 2
; CHECK:       load <2 x i16>, ptr addrspace(1) %src6, align 2
; CHECK:       store <8 x i16> {{.*}}, ptr addrspace(3) %dst, align 16
define amdgpu_kernel void @pack_halfword_phi(ptr addrspace(1) %src, ptr addrspace(3) %dst) {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %active = icmp ult i32 %tid, 16
  br i1 %active, label %read, label %merge

read:
  %src0 = getelementptr inbounds i16, ptr addrspace(1) %src, i64 0
  %x0 = load i16, ptr addrspace(1) %src0, align 2
  %src1 = getelementptr inbounds i16, ptr addrspace(1) %src, i64 1
  %x1 = load i16, ptr addrspace(1) %src1, align 2
  %src2 = getelementptr inbounds i16, ptr addrspace(1) %src, i64 2
  %x2 = load i16, ptr addrspace(1) %src2, align 2
  %src3 = getelementptr inbounds i16, ptr addrspace(1) %src, i64 3
  %x3 = load i16, ptr addrspace(1) %src3, align 2
  %src4 = getelementptr inbounds i16, ptr addrspace(1) %src, i64 4
  %x4 = load i16, ptr addrspace(1) %src4, align 2
  %src5 = getelementptr inbounds i16, ptr addrspace(1) %src, i64 5
  %x5 = load i16, ptr addrspace(1) %src5, align 2
  %src6 = getelementptr inbounds i16, ptr addrspace(1) %src, i64 6
  %x6 = load i16, ptr addrspace(1) %src6, align 2
  %src7 = getelementptr inbounds i16, ptr addrspace(1) %src, i64 7
  %x7 = load i16, ptr addrspace(1) %src7, align 2
  br label %merge

merge:
  %p1 = phi i16 [ 0, %entry ], [ %x1, %read ]
  %p2 = phi i16 [ 0, %entry ], [ %x2, %read ]
  %p3 = phi i16 [ 0, %entry ], [ %x3, %read ]
  %p4 = phi i16 [ 0, %entry ], [ %x4, %read ]
  %p5 = phi i16 [ 0, %entry ], [ %x5, %read ]
  %p6 = phi i16 [ 0, %entry ], [ %x6, %read ]
  %p7 = phi i16 [ 0, %entry ], [ %x7, %read ]
  %p0 = phi i16 [ 0, %entry ], [ %x0, %read ]
  %v0 = insertelement <8 x i16> poison, i16 %p0, i32 0
  %v1 = insertelement <8 x i16> %v0, i16 %p1, i32 1
  %v2 = insertelement <8 x i16> %v1, i16 %p2, i32 2
  %v3 = insertelement <8 x i16> %v2, i16 %p3, i32 3
  %v4 = insertelement <8 x i16> %v3, i16 %p4, i32 4
  %v5 = insertelement <8 x i16> %v4, i16 %p5, i32 5
  %v6 = insertelement <8 x i16> %v5, i16 %p6, i32 6
  %v7 = insertelement <8 x i16> %v6, i16 %p7, i32 7
  store <8 x i16> %v7, ptr addrspace(3) %dst, align 16
  ret void
}
