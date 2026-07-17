# Tensor Address Model

## Old Behavior

The default mode is `SYNTHETIC`. This preserves the existing simulator behavior in
`MemoryAccess::from_instruction()`: normal MOVIN/MOVOUT accesses are converted into aligned DRAM
requests using a synthetic monotonically advancing address stream. That path remains the default so
existing workloads and prior results are not disrupted.

PIM instructions already carry encoded PIM addresses through `TransToMemoryAccess()`.

## New Experimental Behavior

The new mode is `TENSOR_AWARE`. It is enabled with:

```json
"tensor_address_mode": "tensor_aware"
```

When enabled, normal memory requests are translated through `TensorAddressMap`.

`TensorAddressMap` responsibilities:

- assigns a stable physical base address to each tensor ID on first use
- treats instruction source addresses as logical tensor offsets
- aligns translated addresses to the DRAM request size
- decodes physical addresses into channel, bank, and row metadata

The current implementation is a tracing foundation, not an optimization. It does not change
scheduling or placement policy beyond creating deterministic tensor-relative physical addresses.

## Address Translation Flow

```text
Instruction
  tensor_id + src_addrs
      |
      v
TensorAddressMap::translate()
  tensor base + logical offset
      |
      v
aligned physical address
      |
      v
TensorAddressMap::decode()
  channel, bank, row
      |
      v
MemoryAccess + tensor_memory_events.csv
```

## CSV Output

The simulator writes:

```text
tensor_memory_events.csv
```

Fields:

```text
cycle,tensor,logical_offset,physical_address,channel,bank,row,request_type
```

This file is emitted in both modes. In `SYNTHETIC` mode, it documents the legacy synthetic address
stream. In `TENSOR_AWARE` mode, it documents tensor-relative translation.

## Validation Results

Pending local validation:

- `SYNTHETIC`: run the existing GEMV workload and confirm it reaches `Simulation Finished`.
- `TENSOR_AWARE`: run the same workload with `tensor_address_mode=tensor_aware`, confirm it reaches
  `Simulation Finished`, and inspect `tensor_memory_events.csv` for valid channel/bank/row values.

