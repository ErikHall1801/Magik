#pragma once

#include "asset_utilities.h"

#include "relativity_settings.h"
#include "optical_system_settings.h"
#include "color_settings.h"
#include "wavefront_settings.h"

namespace magik
{
    using wavefront_settings_collection_t = host_asset_map_t<wavefront_settings_t>;
    using wavefront_settings_reference_t = host_asset_reference_t<wavefront_settings_t>;

    using relativity_settings_collection_t = host_asset_map_t<relativity_settings_t>;
    using relativity_settings_reference_t = host_asset_reference_t<relativity_settings_t>;

    using color_settings_collection_t = host_asset_map_t<color_settings_t>;
    using color_settings_reference_t = host_asset_reference_t<color_settings_t>;

    using optical_settings_collection_t = host_asset_map_t<optical_settings_t>;
    using optical_settings_reference_t = host_asset_reference_t<optical_settings_t>;

    struct stage_t
    {
        wavefront_settings_collection_t wavefront_settings_collection;
        relativity_settings_collection_t relativity_settings_collection;
        color_settings_collection_t color_settings_collection;
        optical_settings_collection_t optical_settings_collection;

        vec3f box_max = {20.0f, 10.0f, 20.0f};
        vec3f box_min = {-20.0f, -10.0f, -20.0f};
        vec3f light_max = {10.0f, 10.5f, 10.0f};
        vec3f light_min = {-10.0f, 9.5f, -10.0f};
    };

    struct stage_view_t
    {
        wavefront_settings_reference_t wavefront_settings_reference;
        relativity_settings_reference_t relativity_settings_reference;
        color_settings_reference_t color_settings_reference;
        optical_settings_reference_t optical_settings_reference;
    };
}
