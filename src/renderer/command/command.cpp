#include "command.h"

namespace magik
{
    template<typename F> struct command_traits_t;

    template<typename F, typename P> struct command_traits_t<void (F::*)(command_context_t, const P&) const> { using payload_t = P; };
 
    template<e_magik_cqs_command_types cmd_id, e_magik_cqs_command_application_types application_type, typename F> consteval command_element_t command(F)
    {
        using P = typename command_traits_t<decltype(&F::operator())>::payload_t;

        static_assert(std::is_empty_v<F>, "Command lambdas must not capture anything");
        static_assert(std::is_trivially_copyable_v<P> && std::is_standard_layout_v<P>, "Payload must be a plain C struct");
        static_assert(sizeof(P) % 4 == 0, "Payload size must be a multiple of 4");

        return
        {
            static_cast<uint32_t>(cmd_id), 
            sizeof(P), 
            application_type,
            [](command_context_t ctx, const void* raw) -> void
            {
                P cmd; std::memcpy(&cmd, raw, sizeof(P));
                F{}(ctx, cmd);
            }
        };
    }

    template<typename E> constexpr void raise_update_policy(E& current, E level)
    {
        static_assert(std::is_enum_v<E>, "raise() is for update-policy enums");
        if(level > current) current = level;
    }

    template<typename E> constexpr void raise_status(E& current, E level)
    {
        static_assert(std::is_enum_v<E>, "raise() is for status enums");
        if(level > current) current = level;
    }

    static void warning(command_context_t& ctx, const magik_command_header_t& cmd_header, e_magik_result_types c) 
    {
        magik_event_warning_t evt;
        evt.command_header = cmd_header;
        evt.header = magik_event_header_t{MAGIK_EVENT_WARNING, sizeof(magik_event_warning_t), 0};
        evt.warning_type = c;
        push_element<magik_event_header_t>(ctx.cqs_streams.event.write, &evt);
    }

    static void error(command_context_t& ctx, const magik_command_header_t& cmd_header, e_magik_result_types c) 
    {
        magik_event_error_t evt;
        evt.command_header = cmd_header;
        evt.header = magik_event_header_t{MAGIK_EVENT_ERROR, sizeof(magik_event_error_t), 0};
        evt.error_type = c;
        push_element<magik_event_header_t>(ctx.cqs_streams.event.write, &evt);
    }

    static void release_cqs_borrow_registry_element_memory(e_magik_cqs_memory_types memory_type, void* _data)
    {
        switch(memory_type)
        {
            case MAGIK_CQS_MEMORY_HOST:
            {
                free(_data);
                break;
            }

            case MAGIK_CQS_MEMORY_CUDA_HOST_PINNED:
            {
                check_cuda_errors(cudaFreeHost(_data));
                break;
            }

            case MAGIK_CQS_MEMORY_CUDA_UNIFIED:
            case MAGIK_CQS_MEMORY_CUDA_DEVICE:
            {
                check_cuda_errors(cudaFree(_data));
                break;
            }
        }
    }

    static void allocate_cqs_borrow_registry_element_memory(e_magik_cqs_memory_types memory_type, void** _data, size_t size)
    {
        switch(memory_type)
        {
            case MAGIK_CQS_MEMORY_HOST:
            {
                *_data = std::malloc(size);
                break;
            }

            case MAGIK_CQS_MEMORY_CUDA_HOST_PINNED:
            {
                check_cuda_errors(cudaMallocHost(_data, size));
                break;
            }

            case MAGIK_CQS_MEMORY_CUDA_UNIFIED:
            case MAGIK_CQS_MEMORY_CUDA_DEVICE:
            {
                check_cuda_errors(cudaMalloc(_data, size));
                break;
            }
        }
    }

    constexpr auto command_registry = std::to_array<command_element_t>
    ({
        // ##########################
        // ### 1000 - 1999 Memory ###
        // ##########################
        command<MAGIK_COMMAND_RELEASE_SESSION_HANDLE, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_release_session_handle_t& cmd)
            {
                if(!release_cqs_borrow_registry_element_by_session_handle(ctx.cqs_streams.borrow_registry, cmd.session_handle))
                {
                    warning(ctx, cmd.header, MAGIK_RESULT_UNKNOWN_SESSION_HANDLE); return;
                }
            }
        ),



        // ############################################
        // ### 2000 - 2999 Performance & statistics ###
        // ############################################
        command<MAGIK_COMMAND_SUBMIT_STATUS_AND_ACTIVITY, MAGIK_OBSERVING>
        (
            [](command_context_t ctx, const magik_command_submit_status_and_activity_t& cmd)
            {
                magik_event_status_and_activity_submission_t evt{};
                evt.header = magik_event_header_t{MAGIK_EVENT_STATUS_AND_ACTIVITY_SUBMISSION, sizeof(magik_event_status_and_activity_submission_t), cmd.header.user_handle};
                evt.activity = ctx.activity_type;
                evt.status = ctx.status;
                evt.status_reason = ctx.status_reason;
                push_element<magik_event_header_t>(ctx.cqs_streams.event.write, &evt);
            }
        ),

        command<MAGIK_COMMAND_SUBMIT_PERFORMANCE_STATISTICS, MAGIK_OBSERVING>
        (
            [](command_context_t ctx, const magik_command_submit_performance_statistics_t& cmd)
            {
                magik_event_performance_statistics_submission_t evt{};
                evt.header = magik_event_header_t{MAGIK_EVENT_PERFORMANCE_STATISTICS_SUBMISSION, sizeof(magik_event_performance_statistics_submission_t), cmd.header.user_handle};
                evt.latest_total_ms = ctx.performance_statistics.latest_total_cycle_time_ms;
                evt.latest_wavefront_ms = ctx.performance_statistics.latest_wavefront_cycle_time_ms;
                evt.total_borrow_registry_host = ctx.performance_statistics.total_borrow_registry_host;
                evt.total_borrow_registry_device = ctx.performance_statistics.total_borrow_registry_device;
                evt.total_borrow_registry_pinned = ctx.performance_statistics.total_borrow_registry_pinned;
                evt.total_borrow_registry_unified = ctx.performance_statistics.total_borrow_registry_unified;
                evt.total_wavefront_ray_pool = ctx.performance_statistics.total_wavefront_ray_pool;
                evt.total_wavefront_film_pool = ctx.performance_statistics.total_wavefront_film_pool;
                evt.total_wavefront_queue_pool = ctx.performance_statistics.total_wavefront_queue_pool;
                evt.total_render_framebuffer = ctx.performance_statistics.total_render_framebuffer;
                
                evt.paths_in_flight = ctx.performance_statistics.paths_in_flight;
                evt.paths_started = ctx.performance_statistics.paths_started;
                evt.paths_finished = ctx.performance_statistics.paths_finished;
                evt.slots_retired = ctx.performance_statistics.slots_retired;
                evt.work_items_processed = ctx.performance_statistics.work_items_processed;
                evt.lens_items_processed = ctx.performance_statistics.lens_items_processed;
                evt.initial_conditions_processed = ctx.performance_statistics.initial_conditions_processed;
                evt.advance_items_processed = ctx.performance_statistics.advance_items_processed;
                evt.intersect_items_processed = ctx.performance_statistics.intersect_items_processed;
                evt.bxdf_items_processed = ctx.performance_statistics.bxdf_items_processed;
                evt.redistribute_items_processed = ctx.performance_statistics.redistribute_items_processed;

                push_element<magik_event_header_t>(ctx.cqs_streams.event.write, &evt);
            }
        ),



        // ##############################################
        // ### 3000 - 3999 Render framebuffers & AOVs ###
        // ##############################################
        command<MAGIK_COMMAND_SUBMIT_RENDER_FRAMEBUFFER, MAGIK_OBSERVING>
        (
            [](command_context_t ctx, const magik_command_submit_render_framebuffer_t& cmd)
            {
                uint64_t session_handle = cmd.session_handle;
                auto& borrow_registry = ctx.cqs_streams.borrow_registry;
                cqs_borrow_registry_element_t* element;

                if(cmd.session_handle == 0)
                {
                    std::uniform_int_distribution<uint64_t> udist(1,std::numeric_limits<uint64_t>::max());
                    session_handle = udist(borrow_registry.rng);
                    borrow_registry.elements.insert(std::pair(session_handle, cqs_borrow_registry_element_t{}));
                    element = &borrow_registry.elements.find(session_handle)->second;
                    element->memory_type = cmd.memory_type;
                    element->user_data = cmd.header.user_handle;
                    element->_data = nullptr;
                    element->_size = 0;
                }
                else
                { 
                    if(borrow_registry.elements.find(session_handle) == borrow_registry.elements.end()) {warning(ctx, cmd.header, MAGIK_RESULT_UNKNOWN_SESSION_HANDLE); return;}
                    element = &borrow_registry.elements.find(session_handle)->second;
                }

                auto aov_element = ctx.render_framebuffer.aov_collection.find("beauty");
                if(aov_element == ctx.render_framebuffer.aov_collection.end()) {warning(ctx, cmd.header, MAGIK_RESULT_UNKNOWN_AOV_NAME); return;}
                auto& render_framebuffer = aov_element->second;

                size_t size_of_render_framebuffer = size_t(render_framebuffer.x_resolution)*size_t(render_framebuffer.y_resolution)*size_t(render_framebuffer.channels)*sizeof(float);
                if(element->_size != size_of_render_framebuffer)
                {
                    release_cqs_borrow_registry_element_memory(element->memory_type, element->_data);
                    allocate_cqs_borrow_registry_element_memory(element->memory_type, &element->_data, size_of_render_framebuffer);
                    element->_size = size_of_render_framebuffer;
                }

                switch(element->memory_type)
                {
                    case MAGIK_CQS_MEMORY_HOST:
                    case MAGIK_CQS_MEMORY_CUDA_HOST_PINNED:
                    {
                        check_cuda_errors(cudaMemcpy(element->_data, render_framebuffer.d_data, size_of_render_framebuffer, cudaMemcpyDeviceToHost));
                        break;
                    }

                    case MAGIK_CQS_MEMORY_CUDA_UNIFIED:
                    case MAGIK_CQS_MEMORY_CUDA_DEVICE:
                    {
                        check_cuda_errors(cudaMemcpy(element->_data, render_framebuffer.d_data, size_of_render_framebuffer, cudaMemcpyDeviceToDevice));
                        break;
                    }
                }

                magik_event_render_framebuffer_submission_t evt{};
                evt.header = magik_event_header_t{MAGIK_EVENT_RENDER_FRAMEBUFFER_SUBMISSION, sizeof(magik_event_render_framebuffer_submission_t), cmd.header.user_handle};
                evt.session_handle = session_handle;
                evt.x_resolution = render_framebuffer.x_resolution;
                evt.y_resolution = render_framebuffer.y_resolution;
                evt.channels = render_framebuffer.channels;
                evt.data_size = size_of_render_framebuffer;
                evt._data = element->_data;
                evt.memory_type = element->memory_type;
                push_element<magik_event_header_t>(ctx.cqs_streams.event.write, &evt);
            }
        ),

        command<MAGIK_COMMAND_CLEAR_RENDER_BUFFER, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_clear_render_buffer_t& cmd)
            {
                raise_update_policy(ctx.wavefront_update_policy, MAGIK_WAVEFRONT_UPDATE_POLICY_RESET);
            }
        ),

        command<MAGIK_COMMAND_ADD_AOV, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_add_aov_t& cmd)
            {
                std::string aov_name(cmd.name, cmd.length_of_name);
                if(ctx.render_framebuffer.aov_collection.find(aov_name) != ctx.render_framebuffer.aov_collection.end()){warning(ctx, cmd.header, MAGIK_RESULT_AOV_NAME_COLLISION); return;}
                magik::render_framebuffer_base_t fb;
                fb.channels = cmd.channels;
                ctx.render_framebuffer.aov_collection.emplace(aov_name, fb);
                raise_update_policy(ctx.render_framebuffer_update_policy, MAGIK_FRAMEBUFFER_UPDATE_POLICY_REALLOC_RENDERBUFFER);
            }
        ),

        command<MAGIK_COMMAND_REMOVE_AOV, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_remove_aov_t& cmd)
            {
                std::string aov_name(cmd.name, cmd.length_of_name);
                if(ctx.render_framebuffer.aov_collection.find(aov_name) == ctx.render_framebuffer.aov_collection.end()){warning(ctx, cmd.header, MAGIK_RESULT_UNKNOWN_AOV_NAME); return;}
                ctx.render_framebuffer.aov_collection.erase(aov_name);
                raise_update_policy(ctx.render_framebuffer_update_policy, MAGIK_FRAMEBUFFER_UPDATE_POLICY_REALLOC_RENDERBUFFER);
            }
        ),



        // ##########################
        // ### 4000 - 4999 Worker ###
        // ##########################
        command<MAGIK_COMMAND_SET_STATE_RENDER, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_set_state_render_t& cmd)
            {
                ctx.activity_type = MAGIK_RENDERING;
            }
        ),

        command<MAGIK_COMMAND_SET_STATE_PAUSE, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_set_state_pause_t& cmd)
            {
                ctx.activity_type = MAGIK_USER_PAUSE;
            }
        ),



        // ###############################################
        // ### 5000 - 5999 Stage - Relativity settings ###
        // ###############################################
        command<MAGIK_COMMAND_SET_METRIC, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_set_metric_t& cmd)
            {
                raise_update_policy(ctx.wavefront_update_policy, MAGIK_WAVEFRONT_UPDATE_POLICY_RESET);
                ctx.stage.relativity_settings.metric_type = cmd.metric_type;
            }
        ),

        command<MAGIK_COMMAND_SET_ABSOLUTE_ERROR_TOLERANCE, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_set_absolute_error_tolerance_t& cmd)
            {
                if(cmd.absolute_error_tolerance <= 0.0f) { warning(ctx, cmd.header, MAGIK_RESULT_INVALID_VALUE_RANGE); return; }
                raise_update_policy(ctx.wavefront_update_policy, MAGIK_WAVEFRONT_UPDATE_POLICY_RESET);
                ctx.stage.relativity_settings.integrator_absolute_error_tolerance = cmd.absolute_error_tolerance;
            }
        ),

        command<MAGIK_COMMAND_SET_RELATIVE_ERROR_TOLERANCE, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_set_relative_error_tolerance_t& cmd)
            {
                if(cmd.relative_error_tolerance<= 0.0f) { warning(ctx, cmd.header, MAGIK_RESULT_INVALID_VALUE_RANGE); return; }
                raise_update_policy(ctx.wavefront_update_policy, MAGIK_WAVEFRONT_UPDATE_POLICY_RESET);
                ctx.stage.relativity_settings.integrator_relative_error_tolerance = cmd.relative_error_tolerance;
            }
        ),

        command<MAGIK_COMMAND_SET_MAX_SUBSTEPS, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_set_max_substeps_t& cmd)
            {
                if(cmd.max_substeps < 2) { warning(ctx, cmd.header, MAGIK_RESULT_INSUFFICIENT_SUBSTEPS); return; }
                raise_update_policy(ctx.wavefront_update_policy, MAGIK_WAVEFRONT_UPDATE_POLICY_RESET);
                ctx.stage.relativity_settings.n_integrator_max_substep = cmd.max_substeps;
            }
        ),

        command<MAGIK_COMMAND_SET_OBSERVER_LOCAL_PROPER_VELOCITY, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_set_observer_local_proper_velocity_t& cmd)
            {
                if(isnan(cmd.velocity_x*cmd.velocity_y*cmd.velocity_z) || isinf(cmd.velocity_x*cmd.velocity_y*cmd.velocity_z)) {warning(ctx, cmd.header, MAGIK_RESULT_INVALID_VALUE_RANGE); return;}
                raise_update_policy(ctx.wavefront_update_policy, MAGIK_WAVEFRONT_UPDATE_POLICY_RESET);
                ctx.stage.relativity_settings.observer_local_proper_velocity = vec3f{cmd.velocity_x, cmd.velocity_y, cmd.velocity_z};
            }
        ),

        command<MAGIK_COMMAND_SET_CELESTIAL_SPHERE_RADIUS, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_set_celestial_sphere_radius_t& cmd)
            {
                if(isnan(cmd.celestial_sphere_radius) || isinf(cmd.celestial_sphere_radius) || cmd.celestial_sphere_radius < 0.0f) {warning(ctx, cmd.header, MAGIK_RESULT_INVALID_VALUE_RANGE); return;}
                raise_update_policy(ctx.wavefront_update_policy, MAGIK_WAVEFRONT_UPDATE_POLICY_RESET);
                ctx.stage.relativity_settings.celestial_sphere_radius = cmd.celestial_sphere_radius;
            }
        ),

        command<MAGIK_COMMAND_SET_SCHWARZSCHILD_EVENT_HORIZON_SCALAR, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_set_schwarzschild_event_horizon_scalar_t& cmd)
            {
                if(isnan(cmd.scalar) || isinf(cmd.scalar) || cmd.scalar < 1.0f) {warning(ctx, cmd.header, MAGIK_RESULT_INVALID_VALUE_RANGE); return;}
                raise_update_policy(ctx.wavefront_update_policy, MAGIK_WAVEFRONT_UPDATE_POLICY_RESET);
                ctx.stage.relativity_settings.schwarzschild_event_horizon_scalar = cmd.scalar;
            }
        ),

        command<MAGIK_COMMAND_SET_SCHWARZSCHILD_MASS_PARAMETER, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_set_schwarzschild_mass_parameter_t& cmd)
            {
                if(isnan(cmd.mass_parameter) || isinf(cmd.mass_parameter)) {return warning(ctx, cmd.header, MAGIK_RESULT_INVALID_VALUE_RANGE); return;}
                raise_update_policy(ctx.wavefront_update_policy, MAGIK_WAVEFRONT_UPDATE_POLICY_RESET);
                ctx.stage.relativity_settings.schwarzschild_mass_parameter = cmd.mass_parameter;
            }
        ),

        command<MAGIK_COMMAND_SET_KERR_EVENT_HORIZON_SCALAR, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_set_kerr_event_horizon_scalar_t& cmd)
            {
                if(isnan(cmd.scalar) || isinf(cmd.scalar) || cmd.scalar < 1.0f) {return warning(ctx, cmd.header, MAGIK_RESULT_INVALID_VALUE_RANGE); return;}
                raise_update_policy(ctx.wavefront_update_policy, MAGIK_WAVEFRONT_UPDATE_POLICY_RESET);
                ctx.stage.relativity_settings.kerr_event_horizon_scalar = cmd.scalar;
            }
        ),

        command<MAGIK_COMMAND_SET_KERR_MASS_PARAMETER, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_set_kerr_mass_parameter_t& cmd)
            {
                if(isnan(cmd.mass_parameter) || isinf(cmd.mass_parameter) || (cmd.mass_parameter < 0.0f)) {return warning(ctx, cmd.header, MAGIK_RESULT_INVALID_VALUE_RANGE); return;}
                raise_update_policy(ctx.wavefront_update_policy, MAGIK_WAVEFRONT_UPDATE_POLICY_RESET);
                ctx.stage.relativity_settings.kerr_mass_parameter = cmd.mass_parameter;
            }
        ),

        command<MAGIK_COMMAND_SET_KERR_DIMENSIONLESS_SPIN_PARAMETER, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_set_kerr_dimensionless_spin_parameter_t& cmd)
            {
                if(isnan(cmd.dimensionless_spin_parameter) || isinf(cmd.dimensionless_spin_parameter)) {return warning(ctx, cmd.header, MAGIK_RESULT_INVALID_VALUE_RANGE); return;}
                raise_update_policy(ctx.wavefront_update_policy, MAGIK_WAVEFRONT_UPDATE_POLICY_RESET);
                ctx.stage.relativity_settings.kerr_dimensionless_spin_parameter = cmd.dimensionless_spin_parameter;
            }
        ),



        // ###########################################
        // ### 6000 - 6999 Stage - Camera settings ###
        // ###########################################
        command<MAGIK_COMMAND_SET_ACTIVE_CAMERA, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_set_active_camera_t& cmd)
            {

            }
        ),

        command<MAGIK_COMMAND_SET_CAMERA_POSITION, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_set_camera_position_t& cmd)
            {
                vec3f p = vec3f{cmd.position_x, cmd.position_y, cmd.position_z};
                if(isnan(p.length2()) || isinf(p.length2())) {return warning(ctx, cmd.header, MAGIK_RESULT_INVALID_VALUE_RANGE); return;}
                raise_update_policy(ctx.wavefront_update_policy, MAGIK_WAVEFRONT_UPDATE_POLICY_RESET);
                ctx.stage.optical_system_settings.position = p;
            }
        ),

        command<MAGIK_COMMAND_SET_CAMERA_ORIENTATION, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_set_camera_orientation_t& cmd)
            {
                if(isnan(cmd.rotation_x*cmd.rotation_y*cmd.rotation_z) || isinf(cmd.rotation_x*cmd.rotation_y*cmd.rotation_z)) {return warning(ctx, cmd.header, MAGIK_RESULT_INVALID_VALUE_RANGE); return;}
                mat3f m;
                m.make_identity();
                m = m.rotate(cmd.rotation_z, cmd.rotation_y, cmd.rotation_x);
                raise_update_policy(ctx.wavefront_update_policy, MAGIK_WAVEFRONT_UPDATE_POLICY_RESET);
                ctx.stage.optical_system_settings.orientation = m;
            }
        ),

        command<MAGIK_COMMAND_SET_CAMERA_RESOLUTION, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_set_camera_resolution_t& cmd)
            {
                uint32_t x_ = cmd.x_resolution, y_ = cmd.y_resolution;
                if(isnan(x_*y_) || isinf(x_*y_) || (x_ <= 2) || (y_ <= 2)) {return warning(ctx, cmd.header, MAGIK_RESULT_INVALID_VALUE_RANGE); return;}
                raise_update_policy(ctx.wavefront_update_policy, MAGIK_WAVEFRONT_UPDATE_POLICY_REALLOC);
                raise_update_policy(ctx.render_framebuffer_update_policy, MAGIK_FRAMEBUFFER_UPDATE_POLICY_REALLOC_RENDERBUFFER);
                ctx.stage.optical_system_settings.x_resolution = x_;
                ctx.stage.optical_system_settings.y_resolution = y_;
            }
        ),



        // ##########################################
        // ### 7000 - 7999 Stage - Color settings ###
        // ##########################################
        command<MAGIK_COMMAND_SET_N_INTRINSIC_SPECTRAL_IRRADIANCE_BIN, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_set_n_intrinsic_spectral_irradiance_bin_t& cmd)
            {
                if(isnan(cmd.n_isi_bin) || isinf(cmd.n_isi_bin) || (cmd.n_isi_bin > 64) || (cmd.n_isi_bin == 0)) {return warning(ctx, cmd.header, MAGIK_RESULT_INVALID_VALUE_RANGE); return;}
                raise_update_policy(ctx.wavefront_update_policy, MAGIK_WAVEFRONT_UPDATE_POLICY_REALLOC);
                raise_update_policy(ctx.color_pipeline_update_policy, MAGIK_COLOR_PIPELINE_UPDATE_POLICY_STRICT);
                ctx.stage.color_settings.n_isi_bin = cmd.n_isi_bin;
            }
        ),

        command<MAGIK_COMMAND_SET_SAMPLE_DOMAIN_WAVELENGTH_RANGE_NM, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_set_sample_domain_wavelength_range_nm_t& cmd)
            {
                if(isnan(cmd.maximum_wavelength_nm) || isinf(cmd.maximum_wavelength_nm) || isnan(cmd.minimum_wavelength_nm) || isinf(cmd.minimum_wavelength_nm) || (cmd.maximum_wavelength_nm <= cmd.minimum_wavelength_nm) || (cmd.maximum_wavelength_nm <= 0.0f) || (cmd.minimum_wavelength_nm <= 0.0f))
                {
                    return warning(ctx, cmd.header, MAGIK_RESULT_INVALID_VALUE_RANGE); return;
                }

                raise_update_policy(ctx.wavefront_update_policy, MAGIK_WAVEFRONT_UPDATE_POLICY_RESET);
                raise_update_policy(ctx.color_pipeline_update_policy, MAGIK_COLOR_PIPELINE_UPDATE_POLICY_STRICT);
                ctx.stage.color_settings.isi_max_wavelength_nm = cmd.maximum_wavelength_nm;
                ctx.stage.color_settings.isi_min_wavelength_nm = cmd.minimum_wavelength_nm;
            }
        ),

        command<MAGIK_COMMAND_SET_REDISTRIBUTION_STANDARD_DEVIATION_NM, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_set_redistribution_standard_deviation_nm_t& cmd)
            {
                if(isnan(cmd.standard_deviation_nm) || isinf(cmd.standard_deviation_nm) || (cmd.standard_deviation_nm < 0.0f)) {return warning(ctx, cmd.header, MAGIK_RESULT_INVALID_VALUE_RANGE); return;}
                raise_update_policy(ctx.wavefront_update_policy, MAGIK_WAVEFRONT_UPDATE_POLICY_RESET);
                ctx.stage.color_settings.redistribution_standard_deviation_nm = cmd.standard_deviation_nm;
            }
        ),

        command<MAGIK_COMMAND_SET_COLOR_MATCHING_FUNCTION, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_set_color_matching_function_t& cmd)
            {
                raise_update_policy(ctx.wavefront_update_policy, MAGIK_WAVEFRONT_UPDATE_POLICY_RESET);
                raise_update_policy(ctx.color_pipeline_update_policy, MAGIK_COLOR_PIPELINE_UPDATE_POLICY_STRICT);
                ctx.stage.color_settings.cmf_type = cmd.cmf_type;
            }
        ),

        command<MAGIK_COMMAND_SET_SCENE_COLORSPACE, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_set_scene_colorspace_t& cmd)
            {
                raise_update_policy(ctx.wavefront_update_policy, MAGIK_WAVEFRONT_UPDATE_POLICY_RESET);
                raise_update_policy(ctx.color_pipeline_update_policy, MAGIK_COLOR_PIPELINE_UPDATE_POLICY_STRICT);
                ctx.stage.color_settings.scene_colorspace_type = cmd.scene_colorspace;
            }
        ),

        command<MAGIK_COMMAND_SET_VIEW_TRANSFORM, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_set_view_transform_t& cmd)
            {
                raise_update_policy(ctx.color_pipeline_update_policy, MAGIK_COLOR_PIPELINE_UPDATE_POLICY_RELAXED);
                ctx.stage.color_settings.view_transform_type = cmd.view_transform;
            }
        ),

        command<MAGIK_COMMAND_SET_DISPLAY_COLORSPACE, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_set_display_colorspace_t& cmd)
            {
                raise_update_policy(ctx.color_pipeline_update_policy, MAGIK_COLOR_PIPELINE_UPDATE_POLICY_RELAXED);
                ctx.stage.color_settings.display_colorspace_type = cmd.display_colorspace;
            }
        ),

        command<MAGIK_COMMAND_SET_OUTPUT_FORMAT, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_set_output_format_t& cmd)
            {
                raise_update_policy(ctx.color_pipeline_update_policy, MAGIK_COLOR_PIPELINE_UPDATE_POLICY_RELAXED);
                ctx.stage.color_settings.output_format = cmd.output_format;
            }
        ),

        command<MAGIK_COMMAND_SET_WHITE_BALANCE_WHITE_POINT, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_set_white_balance_white_point_t& cmd)
            {
                if(isnan(cmd.white_point_kelvin) || isinf(cmd.white_point_kelvin)) {return warning(ctx, cmd.header, MAGIK_RESULT_INVALID_VALUE_RANGE); return;}
                raise_update_policy(ctx.wavefront_update_policy, MAGIK_WAVEFRONT_UPDATE_POLICY_RESET);
                raise_update_policy(ctx.color_pipeline_update_policy, MAGIK_COLOR_PIPELINE_UPDATE_POLICY_STRICT);
                ctx.stage.color_settings.white_point = cmd.white_point_kelvin;
            }
        ),

        command<MAGIK_COMMAND_SET_WHITE_BALANCE_TINT, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_set_white_balance_tint_t& cmd)
            {
                if(isnan(cmd.tint) || isinf(cmd.tint)) {return warning(ctx, cmd.header, MAGIK_RESULT_INVALID_VALUE_RANGE); return;}
                raise_update_policy(ctx.wavefront_update_policy, MAGIK_WAVEFRONT_UPDATE_POLICY_RESET);
                raise_update_policy(ctx.color_pipeline_update_policy, MAGIK_COLOR_PIPELINE_UPDATE_POLICY_STRICT);
                ctx.stage.color_settings.tint = cmd.tint;
            }
        ),

        command<MAGIK_COMMAND_SET_VIEW_TRANSFORM_REINHARD_EXTENDED_WHITE_LUMINANCE, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_set_view_transform_reinhard_extended_white_luminance_t& cmd)
            {
                if(isnan(cmd.white_luminance) || isinf(cmd.white_luminance)) {return warning(ctx, cmd.header, MAGIK_RESULT_INVALID_VALUE_RANGE); return;}
                raise_update_policy(ctx.color_pipeline_update_policy, MAGIK_COLOR_PIPELINE_UPDATE_POLICY_RELAXED);
                ctx.stage.color_settings.vt_reinhard_extended_white_luminance = cmd.white_luminance;
            }
        ),

        command<MAGIK_COMMAND_SET_VIEW_TRANSFORM_KHRONOS_PBR_NEUTRAL_START_COMPRESSION, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_set_view_transform_khronos_pbr_neutral_start_compression_t& cmd)
            {
                if(isnan(cmd.start_compression) || isinf(cmd.start_compression)) {return warning(ctx, cmd.header, MAGIK_RESULT_INVALID_VALUE_RANGE); return;}
                raise_update_policy(ctx.color_pipeline_update_policy, MAGIK_COLOR_PIPELINE_UPDATE_POLICY_RELAXED);
                ctx.stage.color_settings.vt_khronos_pbr_neutral_start_compression = cmd.start_compression;
            }
        ),

        command<MAGIK_COMMAND_SET_VIEW_TRANSFORM_KHRONOS_PBR_NEUTRAL_DESATURATION, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_set_view_transform_khronos_pbr_neutral_desaturation_t& cmd)
            {
                if(isnan(cmd.desaturation) || isinf(cmd.desaturation)) {return warning(ctx, cmd.header, MAGIK_RESULT_INVALID_VALUE_RANGE); return;}
                raise_update_policy(ctx.color_pipeline_update_policy, MAGIK_COLOR_PIPELINE_UPDATE_POLICY_RELAXED);
                ctx.stage.color_settings.vt_khronos_pbr_neutral_desaturation = cmd.desaturation;
            }
        ),

        command<MAGIK_COMMAND_SET_VIEW_TRANSFORM_GT7_MODE, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_set_view_transform_gt7_mode_t& cmd)
            {
                raise_update_policy(ctx.color_pipeline_update_policy, MAGIK_COLOR_PIPELINE_UPDATE_POLICY_RELAXED);
                ctx.stage.color_settings.vt_gt7_mode = cmd.mode;
            }
        ),

        command<MAGIK_COMMAND_SET_VIEW_TRANSFORM_GT7_SDR_PAPER_WHITE_BALANCE, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_set_view_transform_gt7_sdr_paper_white_balance_t& cmd)
            {
                if(isnan(cmd.sdr_paper_white_balance) || isinf(cmd.sdr_paper_white_balance)) {return warning(ctx, cmd.header, MAGIK_RESULT_INVALID_VALUE_RANGE); return;}
                raise_update_policy(ctx.color_pipeline_update_policy, MAGIK_COLOR_PIPELINE_UPDATE_POLICY_RELAXED);
                ctx.stage.color_settings.vt_gt7_sdr_paper_white = cmd.sdr_paper_white_balance;
            }
        ),

        command<MAGIK_COMMAND_SET_VIEW_TRANSFORM_GT7_REFERENCE_LUMINANCE, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_set_view_transform_gt7_reference_luminance_t& cmd)
            {
                if(isnan(cmd.reference_luminance) || isinf(cmd.reference_luminance)) {return warning(ctx, cmd.header, MAGIK_RESULT_INVALID_VALUE_RANGE); return;}
                raise_update_policy(ctx.color_pipeline_update_policy, MAGIK_COLOR_PIPELINE_UPDATE_POLICY_RELAXED);
                ctx.stage.color_settings.vt_gt7_reference_luminance = cmd.reference_luminance;
            }
        ),

        command<MAGIK_COMMAND_SET_VIEW_TRANSFORM_GT7_JZAZBZ_EXPONENT_SCALE_FACTOR, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_set_view_transform_gt7_jzazbz_exponent_scale_factor_t& cmd)
            {
                if(isnan(cmd.jzazbz_exponent_scale_factor) || isinf(cmd.jzazbz_exponent_scale_factor) || (cmd.jzazbz_exponent_scale_factor < 1.0f)) {return warning(ctx, cmd.header, MAGIK_RESULT_INVALID_VALUE_RANGE); return;}
                raise_update_policy(ctx.color_pipeline_update_policy, MAGIK_COLOR_PIPELINE_UPDATE_POLICY_RELAXED);
                ctx.stage.color_settings.vt_gt7_jzazbz_exponent_scale_factor = cmd.jzazbz_exponent_scale_factor;
            }
        ),

        command<MAGIK_COMMAND_SET_VIEW_TRANSFORM_AGX_LOOK, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_set_view_transform_agx_look_t& cmd)
            {
                raise_update_policy(ctx.color_pipeline_update_policy, MAGIK_COLOR_PIPELINE_UPDATE_POLICY_RELAXED);
                ctx.stage.color_settings.vt_agx_look = cmd.look;
            }
        ),



        // ###########################################
        // ### 8000 - 8999 Stage - Render settings ###
        // ###########################################
        command<MAGIK_COMMAND_SET_N_GEODESIC_STEP_LIMIT, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_set_n_geodesic_step_limit_t& cmd)
            {
                raise_update_policy(ctx.wavefront_update_policy, MAGIK_WAVEFRONT_UPDATE_POLICY_REALLOC);
                ctx.stage.render_settings.n_geodesic_step_limit = cmd.n_geodesic_step_limit;
            }
        ),

        command<MAGIK_COMMAND_SET_N_REFLECTED_LIMIT, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_set_n_reflected_limit_t& cmd)
            {
                raise_update_policy(ctx.wavefront_update_policy, MAGIK_WAVEFRONT_UPDATE_POLICY_RESET);
                ctx.stage.render_settings.n_reflected_limit = cmd.n_reflected_limit;
            }
        ),

        command<MAGIK_COMMAND_SET_X_SAMPLE_MIN_MAX, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_set_x_sample_min_max_t& cmd)
            {
                raise_update_policy(ctx.wavefront_update_policy, MAGIK_WAVEFRONT_UPDATE_POLICY_RESET);
                if(cmd.max < cmd.min) {warning(ctx, cmd.header, MAGIK_RESULT_INVALID_VALUE_RANGE); return; }
                ctx.stage.render_settings.x_sample_max = cmd.max;
                ctx.stage.render_settings.x_sample_min = cmd.min;
            }
        ),

        command<MAGIK_COMMAND_SET_NOISE_THRESHOLD_AND_FLOOR, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_set_noise_threshold_and_floor_t& cmd)
            {
                raise_update_policy(ctx.wavefront_update_policy, MAGIK_WAVEFRONT_UPDATE_POLICY_RESET);
                if((cmd.noise_threshold < 0.0f) || (cmd.noise_floor < 0.0f) || (cmd.noise_threshold < cmd.noise_floor) || (cmd.noise_floor == 0.0f)) {warning(ctx, cmd.header, MAGIK_RESULT_INVALID_VALUE_RANGE); return; }
                ctx.stage.render_settings.noise_threshold = cmd.noise_threshold;
                ctx.stage.render_settings.noise_floor = cmd.noise_floor;
            }
        ),

        command<MAGIK_COMMAND_SET_RAY_POOL_CAPACITY, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_set_ray_pool_capacity_t& cmd)
            {
                raise_update_policy(ctx.wavefront_update_policy, MAGIK_WAVEFRONT_UPDATE_POLICY_REALLOC);
                if(cmd.capacity == 0 || isnan(cmd.capacity) || isinf(cmd.capacity)) {warning(ctx, cmd.header, MAGIK_RESULT_INVALID_VALUE_RANGE); return; }
                ctx.stage.render_settings.ray_pool_capacity = cmd.capacity;
            }
        ),

        command<MAGIK_COMMAND_SET_NOISE_TEST_INTERVAL, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_set_noise_test_interval_t& cmd)
            {
                raise_update_policy(ctx.wavefront_update_policy, MAGIK_WAVEFRONT_UPDATE_POLICY_RESET);
                if(cmd.interval == 0 || isnan(cmd.interval) || isinf(cmd.interval)) {warning(ctx, cmd.header, MAGIK_RESULT_INVALID_VALUE_RANGE); return; }
                ctx.stage.render_settings.noise_test_interval = cmd.interval;
            }
        ),

        command<MAGIK_COMMAND_SET_REFILL_THRESHOLD, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_set_refill_threshold_t& cmd)
            {
                raise_update_policy(ctx.wavefront_update_policy, MAGIK_WAVEFRONT_UPDATE_POLICY_RESET);
                if(cmd.threshold == 0 || isnan(cmd.threshold) || isinf(cmd.threshold)) {warning(ctx, cmd.header, MAGIK_RESULT_INVALID_VALUE_RANGE); return; }
                ctx.stage.render_settings.refill_threshold = cmd.threshold;
            }
        ),

        command<MAGIK_COMMAND_SET_SORT_ENTROPY_THRESHOLD, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_set_sort_entropy_threshold_t& cmd)
            {
                raise_update_policy(ctx.wavefront_update_policy, MAGIK_WAVEFRONT_UPDATE_POLICY_RESET);
                if(cmd.threshold < 0.0f || isnan(cmd.threshold) || isinf(cmd.threshold)) {warning(ctx, cmd.header, MAGIK_RESULT_INVALID_VALUE_RANGE); return; }
                ctx.stage.render_settings.sort_entropy_threshold = cmd.threshold;
            }
        ),

        command<MAGIK_COMMAND_SET_QUEUE_ENTROPY_MEASUREMENT_INTERVAL, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_set_queue_entropy_measurement_interval_t& cmd)
            {
                raise_update_policy(ctx.wavefront_update_policy, MAGIK_WAVEFRONT_UPDATE_POLICY_RESET);
                if(cmd.interval_in_cycles == 0 || isnan(cmd.interval_in_cycles) || isinf(cmd.interval_in_cycles)) {warning(ctx, cmd.header, MAGIK_RESULT_INVALID_VALUE_RANGE); return; }
                ctx.stage.render_settings.sort_entropy_measurement_interval = cmd.interval_in_cycles;
            }
        ),

        command<MAGIK_COMMAND_SET_MORTON_LEAF_CELL_SIZE, MAGIK_MUTATING>
        (
            [](command_context_t ctx, const magik_command_set_morton_leaf_cell_size_t& cmd)
            {
                raise_update_policy(ctx.wavefront_update_policy, MAGIK_WAVEFRONT_UPDATE_POLICY_RESET);
                if(cmd.leaf_size == 0 || isnan(cmd.leaf_size) || isinf(cmd.leaf_size)) {warning(ctx, cmd.header, MAGIK_RESULT_INVALID_VALUE_RANGE); return; }
                ctx.stage.render_settings.morton_leaf_cell_size = cmd.leaf_size;
            }
        ),
    });

    const command_element_t* find_command(uint32_t type)
    {
        for(const auto& e : command_registry) { if(e.id == type) return &e; }
        MAGIK_ASSERT(false, "All commands must be mapped !");
        return nullptr;
    }

    bool try_dispatch_cqs_buffer(base_cqs_double_buffer_t& double_buffer)
    {
        if(!double_buffer.is_swap_ready.load(std::memory_order_acquire)) return false;
        std::swap(double_buffer.read, double_buffer.write);
        if(double_buffer.write->cycles_since_resize > 24) 
        {
            double_buffer.write->elements.shrink_to_fit(); 
            double_buffer.write->cycles_since_resize = 0;
        }
        double_buffer.is_swap_ready.store(false, std::memory_order_release);
        return true;
    }

    bool extract_event_element(base_cqs_buffer_t* event_buffer, event_element_t& evt, size_t& playhead, size_t& command_offset)
    {
        size_t event_buffer_occupancy = (size_t)(event_buffer->elements.size());

        if((event_buffer_occupancy - playhead) < sizeof(magik_event_header_t) / sizeof(uint32_t)) { return false; }

        magik_event_header_t header;
        memcpy(&header, event_buffer->elements.data() + playhead, sizeof(magik_event_header_t));
        size_t event_chunks = header.size / sizeof(uint32_t);

        size_t remaining = event_buffer_occupancy - playhead;
        MAGIK_ASSERT(event_chunks > 0 && event_chunks <= remaining, "Out of bounds event buffer read attempt!");

        evt.id = static_cast<uint32_t>(header.type);
        evt.size = header.size;
        command_offset = playhead;
        playhead += event_chunks;

        return true;
    }

    static bool extract_command_element(base_cqs_buffer_t* command_buffer, command_element_t& cmd, size_t& playhead, size_t& command_offset)
    {
        size_t command_buffer_occupancy = (size_t)(command_buffer->elements.size());

        if((command_buffer_occupancy - playhead) < sizeof(magik_command_header_t) / sizeof(uint32_t)) { return false; }

        magik_command_header_t header;
        memcpy(&header, command_buffer->elements.data() + playhead, sizeof(magik_command_header_t));
        size_t command_chunks = header.size / sizeof(uint32_t);

        size_t remaining = command_buffer_occupancy - playhead;
        MAGIK_ASSERT(command_chunks > 0 && command_chunks <= remaining, "Out of bounds command buffer read attempt!");

        const command_element_t* entry = find_command(header.type);
        MAGIK_ASSERT(entry, "Provided command was not found in the registry");
        MAGIK_ASSERT(entry->size == header.size, "Provided command size does not match registry");
    
        cmd = *entry;
        command_offset = playhead;
        playhead += command_chunks;

        return true;
    }

    static void consume_command_buffer(command_context_t ctx, base_cqs_buffer_t* command_buffer, e_magik_cqs_command_application_types application_type)
    {
        command_element_t cmd_element;
        size_t playhead = 0;
        size_t command_offset = 0;

        while(extract_command_element(command_buffer, cmd_element, playhead, command_offset)) 
        {
            if(cmd_element.application_type == application_type)
            {
                cmd_element.apply(ctx, command_buffer->elements.data() + command_offset);
            }
        }
    }

    void consume_forward_mutating_commands(command_context_t ctx)
    {
        if(ctx.is_swap_ready) return;
        consume_command_buffer(ctx, ctx.cqs_streams.command.read, MAGIK_MUTATING);
    }

    void consume_forward_observing_commands(command_context_t ctx)
    {
        if(ctx.is_swap_ready) return;
        consume_command_buffer(ctx, ctx.cqs_streams.command.read, MAGIK_OBSERVING);
        ctx.cqs_streams.command.read->elements.clear();
        ctx.cqs_streams.command.is_swap_ready.store(true, std::memory_order_release);
    }

    bool release_cqs_borrow_registry_element_by_session_handle(cqs_borrow_registry_t& borrow_registry, uint64_t session_handle)
    {
        auto iter = borrow_registry.elements.find(session_handle);
        if(iter == borrow_registry.elements.end()) return false;
        auto value = iter->second;
        release_cqs_borrow_registry_element_memory(value.memory_type, value._data);
        borrow_registry.elements.erase(iter);
        return true;
    }

    void release_cqs_borrow_registry(cqs_borrow_registry_t& borrow_registry)
    {
        for(auto [key, value] : borrow_registry.elements)
        {
            release_cqs_borrow_registry_element_memory(value.memory_type, value._data);
        }

        borrow_registry.elements.clear();
    }
}
