#include "TensorAddressMap.h"

TensorAddressMap &TensorAddressMap::instance() {
    static TensorAddressMap map;
    return map;
}

addr_type TensorAddressMap::get_or_create_base(uint32_t tensor_id) {
    auto it = _tensor_bases.find(tensor_id);
    if (it != _tensor_bases.end()) return it->second;

    addr_type base = AddressConfig::align(_next_base);
    _tensor_bases[tensor_id] = base;

    const addr_type reservation = std::max<addr_type>(
        Config::global_config.dram_req_size,
        Config::global_config.model_n_embd * Config::global_config.model_n_embd *
            Config::global_config.precision);
    _next_base = AddressConfig::align(base + reservation + Config::global_config.dram_req_size);
    return base;
}

addr_type TensorAddressMap::translate(uint32_t tensor_id, addr_type logical_offset,
                                      uint32_t access_size) {
    addr_type base = get_or_create_base(tensor_id);
    addr_type offset = logical_offset == GARBAGE_ADDR ? 0 : logical_offset;
    addr_type translated = AddressConfig::align(base + offset);

    if (access_size > 0) {
        translated = translated - (translated % access_size);
    }
    return translated;
}

TensorAddress TensorAddressMap::decode(addr_type physical_address) const {
    TensorAddress decoded;
    decoded.physical_address = physical_address;

    const uint32_t channel_bits = LogBase2(Config::global_config.dram_channels);
    const uint32_t col_bits = 4;
    const uint32_t offset_bits = 6;
    const uint32_t bank_bits = 2;
    const uint32_t bankgroup_bits = 2;
    const uint32_t rank_bits = 1;

    addr_type shifted = physical_address >> offset_bits;
    shifted >>= col_bits;

    decoded.channel = shifted & ((1ULL << channel_bits) - 1);
    shifted >>= channel_bits;

    uint32_t bank = shifted & ((1ULL << bank_bits) - 1);
    shifted >>= bank_bits;

    uint32_t bankgroup = shifted & ((1ULL << bankgroup_bits) - 1);
    shifted >>= bankgroup_bits;

    shifted >>= rank_bits;
    decoded.row = shifted;
    decoded.bank = bankgroup * (1U << bank_bits) + bank;

    return decoded;
}

void TensorAddressMap::reset() {
    _tensor_bases.clear();
    _next_base = 0;
}
