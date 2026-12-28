// Compat shim for the vendored SynapseAI_Core descriptor headers.
//
// Upstream `gaudi2/gaudi2_tpc_descriptor.h` includes `asic_reg/gaudi2_blocks.h`,
// which is 54,594 lines of MMIO address `#define`s (~2.3 MB) that the descriptor
// struct headers do not use. The real file lives upstream:
//   HabanaAI/SynapseAI_Core: external_includes/gaudi2/asic_reg/gaudi2_blocks.h
//
// This empty header lets the unmodified `gaudi2_tpc_descriptor.h` compile for the
// CPU-only layout examples without vendoring the 2.3 MB address table.
#ifndef GAUDI2_BLOCKS_COMPAT_H_
#define GAUDI2_BLOCKS_COMPAT_H_
#endif
