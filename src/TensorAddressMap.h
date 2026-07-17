#pragma once

#include "Common.h"

struct TensorAddress {
    addr_type physical_address = 0;
    uint32_t channel = 0;
    uint32_t bank = 0;
    uint32_t row = 0;
};

class TensorAddressMap {
   public:
    static TensorAddressMap &instance();

    addr_type get_or_create_base(uint32_t tensor_id);
    addr_type translate(uint32_t tensor_id, addr_type logical_offset, uint32_t access_size);
    TensorAddress decode(addr_type physical_address) const;
    void reset();

   private:
    TensorAddressMap() = default;

    robin_hood::unordered_map<uint32_t, addr_type> _tensor_bases;
    addr_type _next_base = 0;
};
