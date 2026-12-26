#pragma once
#include <cstdint>
#include <map>
#include <vector>
#include <cuda_runtime.h> 

namespace magik
{
    enum e_magik_update_policy_types
    {
        MAGIK_UPDATE_POLICY_NONE = 0, // Nothing
        MAGIK_UPDATE_POLICY_RELAXED = 1, // Changes which do not invalidate the ISI buffer, i.e those applied at splat time
        MAGIK_UPDATE_POLICY_RESET = 2, // Changes which do invalidate the accumulated irradiance, like changing the position 
        MAGIK_UPDATE_POLICY_REALLOC = 3 // Changes which invalidate the memory, i.e adding an asset
    };

    template<typename T_asset> struct host_asset_reference_t
    {
        uint64_t id;
        T_asset* asset = nullptr;
    };

    template<typename T_asset> struct host_asset_map_t
    {
        static constexpr uint64_t null_id = 0;
        uint64_t active_id = null_id;
        e_magik_update_policy_types update_policy = MAGIK_UPDATE_POLICY_NONE;
        std::map<uint64_t, T_asset> h_map;

        bool add(uint64_t id, const T_asset& asset)
        {
            if(id == null_id) return false;
            return h_map.emplace(id, asset).second;
        }

        bool set(uint64_t id, const T_asset& asset, e_magik_update_policy_types user_policy)
        {
            auto e = h_map.find(id);
            if(e == h_map.end()) return false;
            e->second = asset;
            if(id == active_id) {update_policy = std::max(update_policy, user_policy);}
            return true;
        }

        bool remove(uint64_t id)
        {
            if(h_map.erase(id) == 0) return false;
            if(active_id == id) active_id = null_id;
            return true;
        }

        bool set_active_asset_id(uint64_t id, e_magik_update_policy_types user_policy)
        {
            if(id != null_id && !h_map.contains(id)) return false;
            if(id != active_id) {update_policy = std::max(update_policy, user_policy);}
            active_id = id;
            return true;
        }

        host_asset_reference_t<T_asset> get_reference(uint64_t id)
        {
            auto e = h_map.find(id);
            if(e == h_map.end()) return {};
            return {id, &e->second};
        }

        void reset_update_policy()
        {
            update_policy = MAGIK_UPDATE_POLICY_NONE;
        }
    };

    template<typename T_asset> struct host_stagging_buffer_element_t
    {
        bool is_active = false;
        T_asset asset;
    };

    struct host_stagging_buffer_t
    {

    };

    template<typename T_asset> struct packed_device_asset_arena_element_t
    {

    };

    struct packed_device_asset_arena_t
    {
        
    };
}
