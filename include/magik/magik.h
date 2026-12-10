#ifndef MAGIK_H
#define MAGIK_H

#include <stddef.h>
#include "stdbool.h"
#include <cstddef>
#include <stdint.h>

#if defined(_WIN32)
    #if defined(MAGIK_BUILD_DLL)
        #define MAGIK_API __declspec(dllexport)
    #else
        #define MAGIK_API __declspec(dllimport)
    #endif
#elif defined(__GNUC__) || defined(__clang__)
    #define MAGIK_API __attribute__((visibility("default")))
#else
    #define MAGIK_API
#endif

#ifdef __cplusplus
extern "C" {
#endif



/**
* [SECTION] Version
*/
#define MAGIK_VERSION_NAME "Rhapsody"   // Codename
#define MAGIK_VERSION_MAJOR 0           // New features (In our case before the API switch)
#define MAGIK_VERSION_MINOR 7           // Small changes / additions
#define MAGIK_VERSION_REVISION 0        // Bug fix release



/**
* [SECTION] Error handling & result types
*/
typedef enum e_magik_manager_status_types
{
    MAGIK_STATUS_0 = 0, // Nominal - Internally, everything is fine
    MAGIK_STATUS_1 = 1, // Suspended - Such as bad allocs 
    MAGIK_STATUS_2 = 2, // Rebuild - Such as the CUDA device being dropped
} e_magik_manager_status_types;

typedef enum e_magik_activity_types
{
    MAGIK_IDLE = 0, // Self induced pause after the sample limit was reached
    MAGIK_RENDERING = 1, // Renderer is currently working
    MAGIK_USER_PAUSE = 2 // User imposed pause the renderer cannot automatically escape from 
} e_magik_activity_types; 

/**
* @brief All result types Magik API functions can return to indicate what, if anything, went wrong during the execution. 
*/
typedef enum e_magik_result_types 
{
    MAGIK_RESULT_SUCCESS = 0, // The operation was successful

    // General 100 - 199
    MAGIK_RESULT_NOT_RUNNING = 1, // A runtime function was called before the Magik thread was running. This can happen by out-of-order initalization 
    MAGIK_RESULT_UNKNOWN_ERROR = 2,
    MAGIK_RESULT_INVALID_POINTER = 3,
    MAGIK_RESULT_UNKNOWN_ENUM_TYPE = 4, 
    MAGIK_RESULT_INVALID_CUDA_DEVICE = 5,
    MAGIK_RESULT_INVALID_VALUE_RANGE = 6,

    // Host 200 - 299
    MAGIK_RESULT_HOST_OUT_OF_MEMORY = 100,
    MAGIK_RESULT_HOST_MEMORY_ALLOCATION_FAILED = 101,
    MAGIK_RESULT_HOST_TRACE_ALLOCATED_STEPS_AND_CAPACITY_MISMATCH = 102,

    // Device 300 - 399
    MAGIK_RESULT_DEVICE_OUT_OF_MEMORY = 200,
    MAGIK_RESULT_DEVICE_ALLOCATION_FAILED = 201,
    MAGIK_RESULT_DEVICE_LOST = 202,

    // Command queue system 400 - 499
    MAGIK_RESULT_COMMAND_REJECTED = 400,
    MAGIK_RESULT_PACKED_COMMAND_NOT_ALLIGNED = 401,
    MAGIK_RESULT_COMMAND_DROPPED = 402,
    MAGIK_RESULT_COMMAND_BUFFER_ALLOCATION_FAILED = 403,
    MAGIK_RESULT_COMMAND_SIZE_NOT_A_MULTIPLE_OF_4 = 404,
    MAGIK_RESULT_OUT_OF_BOUNDS_COMMAND_BUFFER_READ = 405,
    MAGIK_RESULT_COMMAND_SIZE_MISMATCH = 406,
    MAGIK_RESULT_INVALID_COMMAND = 407,
    MAGIK_RESULT_UNKNOWN_SESSION_HANDLE = 408,

    // General rendering 500 - 599

    // General relativity 700 - 799
    MAGIK_RESULT_UNKNOWN_METRIC = 700,
    MAGIK_RESULT_INVALID_OBSERVER_POSITION = 701,
    MAGIK_RESULT_INSUFFICIENT_SUBSTEPS = 702,

    // Lens simulation 800 - 899
    MAGIK_RESULT_LENSLETS_OUT_OF_ORDER = 801,
    MAGIK_RESULT_NO_FRONT_LENSLET_ID = 802,
    MAGIK_RESULT_LENSLET_CYLINDER_LARGER_THAN_SURFACE_RADIUS = 803,

    // Arbitrary Output Variables 900 - 999
    MAGIK_RESULT_AOV_INCORRECT_EXTRACT_CALL = 900,
    MAGIK_RESULT_AOV_ALLOCATED_BEFORE_INITIALIZATION = 901,
    MAGIK_RESULT_AOV_SWAPCHAIN_NOT_INITALIZED = 902,
    MAGIK_RESULT_AOV_HEADLESS_CONFIG_MUST_BE_HOST = 903,
    MAGIK_RESULT_UNKNOWN_AOV_NAME = 904,
    MAGIK_RESULT_AOV_NAME_COLLISION = 905,

    // Interops 1000 - 1099
    MAGIK_RESULT_GL_LOADER_FAILED = 1000, // 
    MAGIK_RESULT_GL_FUNCTIONS_NOT_LOADED = 1001, // Did you call magik_gl_init ?
    MAGIK_RESULT_GL_BUFFER_SIZE_MISMATCH = 1002,

    // Color 1100 - 1199
    MAGIK_RESULT_UNKNOWN_COLOR_MATCHING_FUNCTION = 1100,

    // Prohibited
    MAGIK_RESULT_PROHIBITED_FORCE_SIZE = 0x7FFFFFFF // Internal use only. Forces the C compiler to use uint32_t
} e_magik_result_types;



/**
* [SECTION] Info
*/

/**
* @brief Prints system info to the console
* 
*/
MAGIK_API void magik_get_system_info();



/**
* [SECTION] Version checking
*/

/**
* @brief Fetches API version
* 
* @param [out] major major version number
* @param [out] minor minor version number
* @param [out] revision revision number
* @param [out] as_char Formated char of the version number and codename, MAJOR.MINOR.REVISION - Codename, for example "Magik ! 0.1.0 -
* Rhapsody" 
* 
* @return MAGIK_RESULT_SUCCESS
*/
MAGIK_API e_magik_result_types magik_get_version(uint32_t* major, uint32_t* minor, uint32_t* revision, const char** as_char);



/**
* [SECTION] Render manager
*/

/**
* @brief Descriptor for a Magik instance
* 
* @param user_device_id The CUDA device with the given ID will be used for Magiks render loop. 
* @param user_stream The CUDA stream used by Magik. If this field is left as null Magik will initalize a non-blocking stream internally.
* Which is destroyed when the manager terminates. If the field is populated Magik will treat the stream as borrowed and the DCC is 
* responsible for managing it. 
*/
typedef struct magik_manager_descriptor_t
{
    uint32_t user_device_id;
    void* user_stream;
} magik_manager_descriptor_t;

/**
* @brief Opaque stuct for Magiks render state 
*/
typedef struct magik_render_manager* magik_render_manager_t;

/**
* @brief Creates a render manager based on a descriptor. 
* 
* @return MAGIK_RESULT_SUCCESS, MAGIK_INVALID_CUDA_DEVICE, MAGIK_ERROR_COMMAND_BUFFER_ALLOCATION_FAILED
* 
* @warning Calling this function automatically launches Magik's worker thread which will be ideling until the DCC has created a valid 
* render context using the command queue system. The CQS is configured in this function call as well.
*/
MAGIK_API e_magik_result_types magik_render_manager_create(magik_render_manager_t* manager, magik_manager_descriptor_t descriptor);

/**
* @brief Destroys the specified render manager. This triggers the release of all allocated memory for the instance and calls .join()
* on the worker thread. 
*/
MAGIK_API e_magik_result_types magik_render_manager_destroy(magik_render_manager_t manager);



/**
* [SECTION] Color
*/

/**
* @brief Magik is a spectral pathtracer which accumulates spectral irradiance into an internal framebuffer and converts it to color on 
* demand, i.e when the appropriate command to submit the renderbuffer is issued. This conversion from spectral irradiance to color is 
* done by integrating against the color matching functions, CMF's. Moreover, Magik uses the CMF's to construct an inverse CDF for 
* inverse transform sampling during the rendering process. 
*/
typedef enum e_magik_color_matching_function_types
{
    MAGIK_CMF_CIE_1931 = 0
} e_magik_color_matching_function_types;

typedef enum e_magik_scene_colorspace_types
{
    MAGIK_SCENE_COLORSPACE_CIE_XYZ = 0,
    MAGIK_SCENE_COLORSPACE_CIE_RGB = 1,
    MAGIK_SCENE_COLORSPACE_LINEAR_REC709 = 2,
    MAGIK_SCENE_COLORSPACE_LINEAR_REC2020= 3,
    MAGIK_SCENE_COLORSPACE_ACES_CG = 4,
    MAGIK_SCENE_COLORSPACE_ADOBE_RGB_1998 = 5
} e_magik_scene_colorspace_types; 

typedef enum e_magik_display_colorspace_types
{
    MAGIK_DISPLAY_COLORSPACE_SRGB = 0,
    MAGIK_DISPLAY_COLORSPACE_REC709 = 1,
    MAGIK_DISPLAY_COLORSPACE_REC2100_PQ = 2,
    MAGIK_DISPLAY_COLORSPACE_REC2100_HLG = 3,
    MAGIK_DISPLAY_COLORSPACE_DCI_P3_THEATRICAL_WHITE_POINT = 4,
    MAGIK_DISPLAY_COLORSPACE_DISPLAY_P3 = 5,
    MAGIK_DISPLAY_COLORSPACE_ADOBE_RGB = 6
} e_magik_display_colorspace_types;

typedef enum e_magik_view_transform_types
{
    MAGIK_VIEW_TRANSFORM_NONE = 0,
    MAGIK_VIEW_TRANSFORM_REINHARD_SIMPLE = 1,
    MAGIK_VIEW_TRANSFORM_REINHARD_EXTENDED = 2,
    MAGIK_VIEW_TRANSFORM_GRAN_TURISMO_7 = 3,
    MAGIK_VIEW_TRANSFORM_AGX = 4,
    MAGIK_VIEW_TRANSFORM_KHRONOS_PBR_NEUTRAL = 5
} e_magik_view_transform_types;

typedef enum e_magik_gran_turismo_7_mode_types
{
    MAGIK_GRAN_TURISMO_7_MODE_ICTCP = 0,
    MAGIK_GRAN_TURISMO_7_MODE_JZAZBZ = 1
} e_magik_gran_turismo_7_mode_types;

typedef enum e_magik_agx_look_types
{
    MAGIK_AGX_LOOK_NONE = 0,
    MAGIK_AGX_LOOK_GOLDEN = 1,
    MAGIK_AGX_LOOK_PUNCHY = 2
} e_magik_agx_look_types;

typedef enum e_magik_output_format_types
{
    MAGIK_OUTPUT_FORMAT_UNORM8 = 0,
    MAGIK_OUTPUT_FORMAT_UNORM10 = 1,
    MAGIK_OUTPUT_FORMAT_UNORM12 = 2,
    MAGIK_OUTPUT_FORMAT_UNORM16 = 3,
    MAGIK_OUTPUT_FORMAT_FLOAT16 = 4,
    MAGIK_OUTPUT_FORMAT_FLOAT32 = 5,
} e_magik_output_format_types;



/**
* [SECTION] OpenGL CUDA interop
*/

/**
* @brief Signature of an OpenGL loader function, for example glfwGetProcAddress.
*/
typedef void* (*magik_gl_loader_proc)(const char* name);

/**
* @brief Loads Magiks OpenGL entry points. 
* 
* @param [in] loader A function which returns the address of a named OpenGL entry point.
*
* @return MAGIK_RESULT_SUCCESS, MAGIK_ERROR_INVALID_POINTER, MAGIK_ERROR_GL_LOADER_FAILED
*
* @warning Magik links its own copy of the OpenGL loader, so the host application loading OpenGL for itself does not load Magiks. Call 
* this once, with the OpenGL context current on the calling thread, before magik_get_system_info() or usage of OpenGL - CUDA related 
* API functions. 
*/
MAGIK_API e_magik_result_types magik_gl_init(magik_gl_loader_proc loader);

/**
* @brief Registers a DCC provided GL buffer into a cuda_resource. If the DCC wishes to present the render framebuffer using OpenGL
* it must create the GL buffer itself and register it before using the map function. Moreover, the DCC is responsible for ensuring
* that the GL buffer is the correct size. 
*/
MAGIK_API e_magik_result_types magik_gl_register_buffer(uint32_t gl_buffer_id, void** cuda_resource);

/**
* @brief Unregisters a cuda resource. This needs to be done when the DCC, for instance, resized the GL buffer. 
*/
MAGIK_API e_magik_result_types magik_gl_unregister_buffer(void** cuda_resource);

/**
* @brief Transfers a CUDA device pointer to a GL buffer provided by the DCC. This only works for device or unified memory types ! 
*/
MAGIK_API e_magik_result_types magik_gl_map_cuda_resource(void* cuda_resource, const void* d_ptr, size_t size_of_buffer);



/**
* [SECTION] Relativity
*/

typedef enum e_magik_spacetime_metric_types
{
    MINKOWSKI = 0, // Flat spacetime
    SCHWARZSCHILD = 1, // A static non charged non rotating black hole
    KERR = 2 // A static rotating non charged black hole 
} e_magik_spacetime_metric_types;

typedef enum e_magik_test_particle_types
{
    MASSIVE = 0,
    MASSLESS = 1
} e_magik_test_particle_types;

typedef struct magik_trace_geodesic_metric_parameters_t
{
    e_magik_spacetime_metric_types metric_type;
    bool time_reversed;
    float event_horizon_scalar; // > 1 
    float schwarzschild_mass; // In kg
    float kerr_mass; // In kg
    float kerr_spin;
} magik_trace_geodesic_metric_parameters_t;

typedef struct magik_trace_geodesic_integrator_parameters_t
{
    unsigned int n_integrator_max_substep;
    float integrator_absolute_error_tolerance;
    float integrator_relative_error_tolerance;
} magik_trace_geodesic_integrator_parameters_t;

typedef struct magik_trace_geodesic_initial_conditions_t
{
    e_magik_test_particle_types test_particle_type;

    float spatial_position_x;
    float spatial_position_y;
    float spatial_position_z;

    float x_rotation;
    float y_rotation;
    float z_rotation;

    float local_proper_velocity_x;
    float local_proper_velocity_y;
    float local_proper_velocity_z;

    float massive_particle_speed;
} magik_trace_geodesic_initial_conditions_t;

typedef struct magik_trace_geodesic_step_t
{
    float four_position[4];
    float four_momentum[4];
    float moment_derivative[4];
    float four_vector_contraction;
    float affine_parameter;
    float delta_affine_parameter;
} magik_trace_geodesic_step_t;

typedef struct magik_trace_geodesic_container_t
{
    uint64_t capacity;
    uint32_t n_allocated_step;
    uint32_t n_written;
    magik_trace_geodesic_step_t* steps;
} magik_trace_geodesic_container_t; 

/**
* @brief This function enables the DCC to trace geodesics of a test particle in a chosen spacetime metric and set of initial conditions. 
* 
* @warning Magik does not allocate the memory requiered to store the geodesic. The user is responsible for providing the host memory and 
* correctly indicate the number of available slots. This function runs on the caller thread and is not async. 
*/
MAGIK_API e_magik_result_types magik_trace_geodesic(magik_trace_geodesic_container_t* container, magik_trace_geodesic_initial_conditions_t initial_conditions, magik_trace_geodesic_metric_parameters_t metric_parameters, magik_trace_geodesic_integrator_parameters_t integrator_parameters);



/**
* [SECTION] Command Queue System
*/

/**
* @brief The Command Queue System enables the DCC to send commands to and recieve events from Magik. Commands are the primary way in which
* the DCC controls Magik. Virtually all actions outside the initial setup are funneled through this system. The CQS is inherently async in
* nature and safeguards against bad inputs. 
*/ 
#if defined(__cplusplus) && __cplusplus >= 201103L
    #define MAGIK_ALIGN8 alignas(8)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
    #include <stdalign.h>
    #define MAGIK_ALIGN8 alignas(8)
#elif defined(_MSC_VER)
    #define MAGIK_ALIGN8 __declspec(align(8))
#elif defined(__GNUC__) || defined(__clang__)
    #define MAGIK_ALIGN8 __attribute__((aligned(8)))
#else
    #define MAGIK_ALIGN8
#endif 

/**
* @brief When the DCC requests data from Magik it is often too large to fit into the event stream itself. In this case Magik will allocate 
* memory to store the data. Depending on the command the DCC can chose which type of memory should be used. 
*/
typedef enum e_magik_cqs_memory_types
{
    MAGIK_CQS_MEMORY_HOST = 0, // Allocated with std::malloc()
    MAGIK_CQS_MEMORY_CUDA_HOST_PINNED = 2, // Page locked memory
    MAGIK_CQS_MEMORY_CUDA_UNIFIED = 3, // Memory which is shared between CPU and GPU
    MAGIK_CQS_MEMORY_CUDA_DEVICE = 4 // Memory which resides on the CUDA device 
} e_magik_cqs_memory_types;

/**
* @brief The list of all commands the DCC can issue to Magik. Commands are either "Fire and Forget" or will intentionally put a response
* on the event stream. For example, when the DCC requests Magik to submit the renderbuffer, at some point in the near future an event will
* appear in the stream which carries the buffer. 
* The enum values for command types span the range [1000 - 19999]
*/
typedef enum e_magik_cqs_command_types
{
    // ##########################
    // ### 1000 - 1999 Memory ###
    // ##########################
    /**
    * @brief This command instructs Magik to release memory associated with a previously returned handle from the event stream. The DCC is 
    * not strictly requiered to release all handles, since Magik keeps track of all allocations internally and will release everything on 
    * shutdown. It is however recommended to do so. Magik is guarenteed to not release memory itself before the call to shutdown.  
    */
    MAGIK_COMMAND_RELEASE_SESSION_HANDLE = 1000,



    // ############################################
    // ### 2000 - 2999 Performance & statistics ###
    // ############################################
    /**
    * @brief Requests the renderers current status and activity. 
    */
    MAGIK_COMMAND_SUBMIT_STATUS_AND_ACTIVITY = 2000,

    /**
    * @brief Requests the renderers latest and average cycle times.  
    */
    MAGIK_COMMAND_SUBMIT_PERFORMANCE_STATISTICS = 2001,



    // ##############################################
    // ### 3000 - 3999 Render framebuffers & AOVs ###
    // ##############################################
    /**
    * @brief Requests the current renderbuffer to be send to the DCC over the CQS event stream. The struct associated with this command contains 
    * a "session handle" field. This member is the key into Magik's interal borrow registry and allows it to reuse memory. If the field is set
    * to 0 Magik will treat this as a new request and allocate memory for the buffer. If it is none zero Magik will attempt to find to reuse
    * the memory. If the session handle is not found Magik will return a warning. 
    * The event associated with this command is MAGIK_EVENT_RENDER_FRAMEBUFFER_SUBMISSION. If the initial session handle was 0, it will be 
    * none zero in this event. The DCC can reuse the returned session handle when resubmitting this command to reuse the memory region. 
    * Note, once a session handle is sent back to Magik the memory associated with it is no longer borrowed to the DCC ! Magik may reallocate 
    * the region or otherwise change it which invalidates the pointer ! The DCC should not attempt to access memory it has, through the handle
    * returned to Magik ! 
    * The DCC can create a swapchain using the CQS by resubmitting this command, with the same handle, over and over again. 
    */
    MAGIK_COMMAND_SUBMIT_RENDER_FRAMEBUFFER = 3000,

    /**
    * @brief Force clears the render buffer
    */
    MAGIK_COMMAND_CLEAR_RENDER_BUFFER = 3001, 

    /**
    * @brief Add new AOV
    */
    MAGIK_COMMAND_ADD_AOV = 3002,

    /**
    * @brief Delete AOV
    */
    MAGIK_COMMAND_REMOVE_AOV = 3003,



    // ##########################
    // ### 4000 - 4999 Worker ###
    // ##########################
    /**
    * @brief Sets the internal render flag to "Rendering"
    */
    MAGIK_COMMAND_SET_STATE_RENDER = 4000,

    /**
    * @brief Sets the internal render flag to "Pause"
    */
    MAGIK_COMMAND_SET_STATE_PAUSE = 4001,



    // ###############################################
    // ### 5000 - 5999 Stage - Relativity settings ###
    // ###############################################
    /**
    * @brief Sets the global spacetime metric
    */
    MAGIK_COMMAND_SET_METRIC = 5000,

    /**
    * @brief Sets the integrators tolerances and maximum number of per iteration substeps. 
    */
    MAGIK_COMMAND_SET_ABSOLUTE_ERROR_TOLERANCE = 5100,
    MAGIK_COMMAND_SET_RELATIVE_ERROR_TOLERANCE = 5101,
    MAGIK_COMMAND_SET_MAX_SUBSTEPS = 5102,

    /**
    * @brief Sets the observers, cameras, local proper velocity. This velocity can nominally exceed the speed of light which leads to correct
    * looking but unphysical results. Magik does not enforce a local proper velocity smaller than c however.  
    */
    MAGIK_COMMAND_SET_OBSERVER_LOCAL_PROPER_VELOCITY = 5200,

    /**
    * @brief Set the radius of the celestial sphere centered about the observer. 
    */
    MAGIK_COMMAND_SET_CELESTIAL_SPHERE_RADIUS = 5300,

    /**
    * @brief Sets the schwarzschild black hole event horizon scale multiplier. This value cannot be less than 1. The scalar increases the size of 
    * the horizon slightly to prevent geodesics from taking too long to hit the boundary. 
    */
    MAGIK_COMMAND_SET_SCHWARZSCHILD_EVENT_HORIZON_SCALAR = 5400,

    /** 
    * @brief Sets the schwarzschild black holes mass parameter in kg. Magik supports a negative mass. This is a mathematically valid, if physically 
    * meaningless solution.  
    */
    MAGIK_COMMAND_SET_SCHWARZSCHILD_MASS_PARAMETER = 5401,
    
    /**
    * @brief Sets the Kerr black hole event horizon scalar. This value cannot be smaller than 1. It artifically scales the event horizon to  ensure 
    * geodesics terminate without spending hundreds of steps orbiting. 
    */
    MAGIK_COMMAND_SET_KERR_EVENT_HORIZON_SCALAR = 5402,
    
    /**
    * @brief Sets the kerr black hole's mass parameter in kg. This value cannot be negative. 
    */
    MAGIK_COMMAND_SET_KERR_MASS_PARAMETER = 5403,
    
    /**
    * @brief Sets the kerr black hole's dimensionless spin parameter. Conventionally the spin parameter would be denoted as the angular momentum over 
    * mass. The angular momentum is factored out to arrive at a dimensionless quantity. For physical results use values between -1 and 1. Values outside 
    * this range are rendered and represent a naked singularity. 
    */
    MAGIK_COMMAND_SET_KERR_DIMENSIONLESS_SPIN_PARAMETER = 5404,



    // ###########################################
    // ### 6000 - 6999 Stage - Camera settings ###
    // ###########################################
    /**
    * @brief Set the active camera id
    */
    MAGIK_COMMAND_SET_ACTIVE_CAMERA = 6000,

    /**
    * @brief Set the position of a camera
    */
    MAGIK_COMMAND_SET_CAMERA_POSITION = 6001,

    /**
    * @brief Set the pitch, yaw and roll of a camera
    */
    MAGIK_COMMAND_SET_CAMERA_ORIENTATION = 6002,

    /**
    * @brief Set the resolution of the camera, values less or equal to 2 are guarded against.
    */
    MAGIK_COMMAND_SET_CAMERA_RESOLUTION = 6003,



    // ##########################################
    // ### 7000 - 7999 Stage - Color settings ###
    // ##########################################
    /**
    * @brief Magik accumulates irradiance, energy, onto a per pixel buffer whoms dimensions are set by this command. The bins are equally spaced 
    * apart in the spectral domain. A higher number of bins results in higher color accuracy, yet a count past 36 runs into deminishing returns. 
    * "Intrinsic" in this case simply refers to the fact Magik does not accumulate raw irradiance, but instead the energy after having passed 
    * through the sensor. This means the sensor specific response, such as Halation, is baked into the buffer.
    */
    MAGIK_COMMAND_SET_N_INTRINSIC_SPECTRAL_IRRADIANCE_BIN = 7000,

    /**
    * @brief Sets the bounds of the spectral domain in which Magik samples random wavelengths. This range should generally be the same as the 
    * chosen color matching function. The values need to be provided in nanometres. 
    */
    MAGIK_COMMAND_SET_SAMPLE_DOMAIN_WAVELENGTH_RANGE_NM = 7001,
    
    /**
    * @brief Magik samples individual wavelengths continiously in the user-defined domain. Yet the spectral radiance, per sample energy, is 
    * ultimatley converted to and discriticed into the intrinisc spectral irradiance buffer. To avoid spectral aliasing the energy is not simply 
    * added to the closest bin, but redistributed across adjacent ones. The kernel used is a gaussian normal distribution. The SD of which is set 
    * by this command and measured in nanometre. 
    */
    MAGIK_COMMAND_SET_REDISTRIBUTION_STANDARD_DEVIATION_NM = 7003,

    /**
    * @brief Set the color matching function Magik uses to convert the intrinsic spectral irradiance buffer into the CIE color system. 
    */
    MAGIK_COMMAND_SET_COLOR_MATCHING_FUNCTION = 7100,

    /**
    * @brief I dont know what to write here. These all explain themselves. 
    */
    MAGIK_COMMAND_SET_SCENE_COLORSPACE = 7101,
    MAGIK_COMMAND_SET_VIEW_TRANSFORM = 7102,
    MAGIK_COMMAND_SET_DISPLAY_COLORSPACE = 7103,
    MAGIK_COMMAND_SET_OUTPUT_FORMAT = 7104,

    MAGIK_COMMAND_SET_WHITE_BALANCE_WHITE_POINT = 7200,
    MAGIK_COMMAND_SET_WHITE_BALANCE_TINT = 7201,

    MAGIK_COMMAND_SET_VIEW_TRANSFORM_REINHARD_EXTENDED_WHITE_LUMINANCE = 7300,

    MAGIK_COMMAND_SET_VIEW_TRANSFORM_KHRONOS_PBR_NEUTRAL_START_COMPRESSION = 7301,
    MAGIK_COMMAND_SET_VIEW_TRANSFORM_KHRONOS_PBR_NEUTRAL_DESATURATION = 7302,

    MAGIK_COMMAND_SET_VIEW_TRANSFORM_GT7_MODE = 7304,
    MAGIK_COMMAND_SET_VIEW_TRANSFORM_GT7_SDR_PAPER_WHITE_BALANCE = 7305,
    MAGIK_COMMAND_SET_VIEW_TRANSFORM_GT7_REFERENCE_LUMINANCE = 7306,
    MAGIK_COMMAND_SET_VIEW_TRANSFORM_GT7_JZAZBZ_EXPONENT_SCALE_FACTOR = 7307,

    MAGIK_COMMAND_SET_VIEW_TRANSFORM_AGX_LOOK = 7308,



    // ###########################################
    // ### 8000 - 8999 Stage - Render settings ###
    // ###########################################
    /**
    * @brief Sets the maximum number of geodesic steps Magik is allowed to take throughout an entire path's trajectory. This is not the same 
    * as the bounce limits ! For every interaction, such as reflections, many geodesic steps might be consumed. 
    */
    MAGIK_COMMAND_SET_N_GEODESIC_STEP_LIMIT = 8000,
    
    /**
    * @brief Sets the maximum number of reflections.
    */
    MAGIK_COMMAND_SET_N_REFLECTED_LIMIT = 8002,

    /**
    * @brief Sets the minimum and maximum sampling bounds for each ray in the wavefront. As a relativistic renderer Magik's rays have a higher 
    * baseline cost and greater delta between them. A ray which missed the event horizon will requiere orders of magnitude less computations than
    * a grazing one. The wavefront architecture allows for quick rays to converge without having to wait for the slowest onces. Convergence is 
    * measured by taking into account the ray's x sample number and noise level. A ray will be considered converged if it has completed more than 
    * the minimum X samples and either matched the maximum or went below the noise threshold. When this happens Magik refills the queue and, over 
    * time, focuses resources on slow regions.
    * The maximum value should be considered as a worst case upper bound. Most rays should not reach it. The min, on the other hand, needs to be 
    * chosen carefully. An insufficent value could allow for rays that, through sheer randomness, have a small difference at low sample counts to
    * be consdered converged. However, a low value allows rays to be marked as converged more quickly. A good default value is 64.  
    * Magik does not support continious sampling. Values of 0 do not allow the renderer to go on forever ! 
    * This commands range is [0-Inf].
    */
    MAGIK_COMMAND_SET_X_SAMPLE_MIN_MAX = 8100, 

    /**
    * @brief The noise threshold is one of the two metrics Magik uses to determine if a ray has converged within the wavefront. It is based on the 
    * difference between a pixels previews and current linear color. If this difference is smaller or equal to the noise threshold the ray is 
    * considered converged. This commands range is [0-Inf].
    */
    MAGIK_COMMAND_SET_NOISE_THRESHOLD_AND_FLOOR = 8101,

    /**
    * @brief Magik's ray pool is an object within the wavefront sampler that contains all in flight rays. It contains all variables requiered for 
    * the relativistic light path evaluation. The capacity of the pool determines how many geodesics can be processed in parallel. This value does 
    * not have to be equal to the number of pixels. It can be bigger or smaller and should largely be changed to reduce Magik's memory demand. 
    * A good default value range is between 2 and 4 million. This commands range is [1-Inf].
    */
    MAGIK_COMMAND_SET_RAY_POOL_CAPACITY = 8102,

    /**
    * @brief Magik uses the second momentum method to estimate the error in a pixel's color. The error is computed and compared agains the user 
    * chosen noise threshold on a periodic basis set by this command. The computation, comparison and possible eviction of ray's from the 
    * wavefront are not for free. A good default value is 32. This commands range is [1-Inf]. This is an advanced setting !
    */
    MAGIK_COMMAND_SET_NOISE_TEST_INTERVAL = 8200,

    /**
    * @brief Magik's wavefront sampler works by evolving a ray pool through the various path tracing stages, such as advancing the geodesic, TLAS
    * BLAS intersection tests or the bxdf. At each step ray's might be evicted from the pool for various reasons. They may have converged, hit nothing
    * or run out of steps. Instead of letting the pool drain Magik will keep refill the pool to capacity once its occupancy has dropped below the 
    * user chosen value. For example, if the ray pool contains 2 million rays and the refill threshold is set at 0.5 (50%), then Magik will refill the
    * pool to 2 million rays in flight once it dropped below 1 million. 
    * The gap between refills is intentional. It is better to refill the pool with hundreds of thousands or millions or rays at once as opposed to a 
    * few dozen for memory coherence and overhead reasons. The user should remember that refilling the queue is not free. A good default value is 0.5.
    * This commands range is [0-1]. 
    * This is considered an advanced setting ! 
    */
    MAGIK_COMMAND_SET_REFILL_THRESHOLD = 8201,

    /**
    * @brief Magik's wavefront sampler is composed of various internal queue's which hold ray id's. Over time the queue's become increasingly
    * disordered which hurts performance as, for instance, memory access patterns become essentially random. Sorting improves coherence but is not 
    * free. Instead of a fixed interval between sorts Magik uses a dynamic heuristic to measure the disorder of a queue and sort it on demand.
    * The value is normalized [0-1] where 1 means a sort only happens when the queue has reached maximum possible disorder. A good default value 
    * is [TO BE DETERMINED]. This commands range is [0-1]. This is an advanced setting !  
    */
    MAGIK_COMMAND_SET_SORT_ENTROPY_THRESHOLD = 8202,

    /**
    * @brief Magik uses an entropy-like metric to determine how disordered the wavefront's queue's are. Taking these periodic measurements is not 
    * cheap itself. This command sets after how many cycles the metrics are measured. Do note, the sample count is a variable local to each ray in 
    * flight. Thus it cannot be used to determine measurements intervals. Instead cycles are measured, which can be imagined as advacing the wavefront 
    * by N steps. 
    * A decent default value is 128. This commands range is [0-Inf]. This is considered an advanced setting ! 
    */
    MAGIK_COMMAND_SET_QUEUE_ENTROPY_MEASUREMENT_INTERVAL = 8203,

    /**
    * @brief The morton hierarchy is used by Magik to determine where ray's draw work from during the refilling process. The hierarchy imagines a spatial
    * partitioning grid over the image with increasing sizes. For a setting of 2, the leaf cell containes 4 rays, the next 4x4 = 16, the next 8x8 and so 
    * on. Since many rays might attempt to draw work at once atomic operations are used. Smaller leaf sizes reduce contention between threads. Larger cells
    * draw work from more regions of the image, allowing for quicker decisions. A good default value is 4x4. This is considered an advanced setting ! 
    */
    MAGIK_COMMAND_SET_MORTON_LEAF_CELL_SIZE = 8204,
} e_magik_cqs_command_types;

/**
* @brief Command data types.
*/
typedef struct MAGIK_ALIGN8 magik_command_header_t
{
    uint32_t type; // The command type from the enum above
    uint32_t size; // Size of the whole struct, including the header
    uint64_t user_handle; // An arbitrary value set by the user to, for example, identify specific commands in the event stream
} magik_command_header_t;

// ##########################
// ### 1000 - 1999 Memory ###
// ##########################
typedef struct MAGIK_ALIGN8 magik_command_release_session_handle_t
{
    magik_command_header_t header;
    uint64_t session_handle; 
} magik_command_release_session_handle_t;

// ############################################
// ### 2000 - 2999 Performance & statistics ###
// ############################################
typedef struct MAGIK_ALIGN8 magik_command_submit_status_and_activity_t
{
    magik_command_header_t header;
} magik_command_submit_status_and_activity_t;

typedef struct MAGIK_ALIGN8 magik_command_submit_performance_statistics_t
{
    magik_command_header_t header;
} magik_command_submit_performance_statistics_t;

// ##############################################
// ### 3000 - 3999 Render framebuffers & AOVs ###
// ##############################################
typedef struct MAGIK_ALIGN8 magik_command_submit_render_framebuffer_t
{
    magik_command_header_t header;
    uint64_t session_handle; 
    e_magik_cqs_memory_types memory_type;
    char name[100];
} magik_command_submit_render_framebuffer_t;

typedef struct MAGIK_ALIGN8 magik_command_clear_render_buffer_t
{
    magik_command_header_t header;
} magik_command_clear_render_buffer_t;

typedef struct MAGIK_ALIGN8 magik_command_add_aov_t
{
    magik_command_header_t header;
    uint32_t length_of_name;
    char name[200];
    uint32_t channels;
} magik_command_add_aov_t;

typedef struct MAGIK_ALIGN8 magik_command_remove_aov_t
{
    magik_command_header_t header;
    uint32_t length_of_name;
    char name[200];
} magik_command_remove_aov_t;

// ##########################
// ### 4000 - 4999 Worker ###
// ##########################
typedef struct MAGIK_ALIGN8 magik_command_set_state_render_t
{
    magik_command_header_t header;
} magik_command_set_state_render_t;

typedef struct MAGIK_ALIGN8 magik_command_set_state_pause_t
{
    magik_command_header_t header;
} magik_command_set_state_pause_t;

// ###############################################
// ### 5000 - 5999 Stage - Relativity settings ###
// ###############################################
typedef struct MAGIK_ALIGN8 magik_command_set_metric_t
{
    magik_command_header_t header;
    e_magik_spacetime_metric_types metric_type;
} magik_command_set_metric_t;

typedef struct MAGIK_ALIGN8 magik_command_set_absolute_error_tolerance_t
{
    magik_command_header_t header;
    float absolute_error_tolerance; // Recommended value: 1e-3f
} magik_command_set_absolute_error_tolerance_t;

typedef struct MAGIK_ALIGN8 magik_command_set_relative_error_tolerance_t
{
    magik_command_header_t header;
    float relative_error_tolerance; // Recommended value: 1e-10f
} magik_command_set_relative_error_tolerance_t;

typedef struct MAGIK_ALIGN8 magik_command_set_max_substeps_t
{
    magik_command_header_t header;
    uint32_t max_substeps; // Recommended value: 56
} magik_command_set_max_substeps_t;

typedef struct MAGIK_ALIGN8 magik_command_set_observer_local_proper_velocity_t
{
    magik_command_header_t header;
    float velocity_x;
    float velocity_y;
    float velocity_z;
} magik_command_set_observer_local_proper_velocity_t;

typedef struct MAGIK_ALIGN8 magik_command_set_celestial_sphere_radius_t
{
    magik_command_header_t header;
    float celestial_sphere_radius; // Recommended value: 1000.0
} magik_command_set_celestial_sphere_radius_t;

typedef struct MAGIK_ALIGN8 magik_command_set_schwarzschild_event_horizon_scalar_t
{
    magik_command_header_t header;
    float scalar; // Recommended value: 1.001
} magik_command_set_schwarzschild_event_horizon_scalar_t;

typedef struct MAGIK_ALIGN8 magik_command_set_schwarzschild_mass_parameter_t
{
    magik_command_header_t header;
    float mass_parameter; // Recommended value: 6.7329546075E26f
} magik_command_set_schwarzschild_mass_parameter_t;

typedef struct MAGIK_ALIGN8 magik_command_set_kerr_event_horizon_scalar_t
{
    magik_command_header_t header;
    float scalar; // Recommended value: 1.001
} magik_command_set_kerr_event_horizon_scalar_t;

typedef struct MAGIK_ALIGN8 magik_command_set_kerr_mass_parameter_t
{
    magik_command_header_t header;
    float mass_parameter; // Recommended value: 6.7329546075E26f
} magik_command_set_kerr_mass_parameter_t;

typedef struct MAGIK_ALIGN8 magik_command_set_kerr_dimensionless_spin_parameter_t
{
    magik_command_header_t header;
    float dimensionless_spin_parameter; // Recommended value: 0.999f
} magik_command_set_kerr_dimensionless_spin_parameter_t;

// ###########################################
// ### 6000 - 6999 Stage - Camera settings ###
// ###########################################
typedef struct MAGIK_ALIGN8 magik_command_set_active_camera_t
{
    magik_command_header_t header;
    uint32_t id;
} magik_command_set_active_camera_t;

typedef struct MAGIK_ALIGN8 magik_command_set_camera_position_t
{
    magik_command_header_t header;
    uint32_t id;
    float position_x;
    float position_y;
    float position_z;
} magik_command_set_camera_position_t;

typedef struct MAGIK_ALIGN8 magik_command_set_camera_orientation_t
{
    magik_command_header_t header;
    uint32_t id;
    float rotation_x;
    float rotation_y;
    float rotation_z;
} magik_command_set_camera_orientation_t;

typedef struct MAGIK_ALIGN8 magik_command_set_camera_resolution_t
{
    magik_command_header_t header;
    uint32_t x_resolution;
    uint32_t y_resolution;
} magik_command_set_camera_resolution_t;

// ##########################################
// ### 7000 - 7999 Stage - Color settings ###
// ##########################################
typedef struct MAGIK_ALIGN8 magik_command_set_n_intrinsic_spectral_irradiance_bin_t
{
    magik_command_header_t header;
    uint32_t n_isi_bin; // Recommended value: 24
} magik_command_set_n_intrinsic_spectral_irradiance_bin_t;

typedef struct MAGIK_ALIGN8 magik_command_set_sample_domain_wavelength_range_nm_t
{
    magik_command_header_t header;
    float maximum_wavelength_nm; // Recommended value: 830.0f
    float minimum_wavelength_nm; // Recommended value: 380.0f
} magik_command_set_sample_domain_wavelength_range_nm_t;

typedef struct MAGIK_ALIGN8 magik_command_set_redistribution_standard_deviation_nm_t
{
    magik_command_header_t header;
    float standard_deviation_nm; // Recommended value: 10.0f
} magik_command_set_redistribution_standard_deviation_nm_t;

typedef struct MAGIK_ALIGN8 magik_command_set_color_matching_function_t
{
    magik_command_header_t header;
    e_magik_color_matching_function_types cmf_type;
} magik_command_set_color_matching_function_t;

typedef struct MAGIK_ALIGN8 magik_command_set_scene_colorspace_t
{
    magik_command_header_t header;
    e_magik_scene_colorspace_types scene_colorspace;
} magik_command_set_scene_colorspace_t;

typedef struct MAGIK_ALIGN8 magik_command_set_view_transform_t
{
    magik_command_header_t header;
    e_magik_view_transform_types view_transform;
} magik_command_set_view_transform_t;

typedef struct MAGIK_ALIGN8 magik_command_set_display_colorspace_t
{
    magik_command_header_t header;
    e_magik_display_colorspace_types display_colorspace;
} magik_command_set_display_colorspace_t;

typedef struct MAGIK_ALIGN8 magik_command_set_output_format_t
{
    magik_command_header_t header;
    e_magik_output_format_types output_format;
} magik_command_set_output_format_t;

typedef struct MAGIK_ALIGN8 magik_command_set_white_balance_white_point_t
{
    magik_command_header_t header;
    float white_point_kelvin;
} magik_command_set_white_balance_white_point_t;

typedef struct MAGIK_ALIGN8 magik_command_set_white_balance_tint_t
{
    magik_command_header_t header;
    float tint;
} magik_command_set_white_balance_tint_t;

typedef struct MAGIK_ALIGN8 magik_command_set_view_transform_reinhard_extended_white_luminance_t
{
    magik_command_header_t header;
    float white_luminance;
} magik_command_set_view_transform_reinhard_extended_white_luminance_t;

typedef struct MAGIK_ALIGN8 magik_command_set_view_transform_khronos_pbr_neutral_start_compression_t
{
    magik_command_header_t header;
    float start_compression;
} magik_command_set_view_transform_khronos_pbr_neutral_start_compression_t;

typedef struct MAGIK_ALIGN8 magik_command_set_view_transform_khronos_pbr_neutral_desaturation_t
{
    magik_command_header_t header;
    float desaturation;
} magik_command_set_view_transform_khronos_pbr_neutral_desaturation_t;

typedef struct MAGIK_ALIGN8 magik_command_set_view_transform_gt7_mode_t
{
    magik_command_header_t header;
    e_magik_gran_turismo_7_mode_types mode;
} magik_command_set_view_transform_gt7_mode_t;

typedef struct MAGIK_ALIGN8 magik_command_set_view_transform_gt7_sdr_paper_white_balance_t
{
    magik_command_header_t header;
    float sdr_paper_white_balance;
} magik_command_set_view_transform_gt7_sdr_paper_white_balance_t;

typedef struct MAGIK_ALIGN8 magik_command_set_view_transform_gt7_reference_luminance_t
{
    magik_command_header_t header;
    float reference_luminance;
} magik_command_set_view_transform_gt7_reference_luminance_t;

typedef struct MAGIK_ALIGN8 magik_command_set_view_transform_gt7_jzazbz_exponent_scale_factor_t
{
    magik_command_header_t header;
    float jzazbz_exponent_scale_factor;
} magik_command_set_view_transform_gt7_jzazbz_exponent_scale_factor_t;

typedef struct MAGIK_ALIGN8 magik_command_set_view_transform_agx_look_t
{
    magik_command_header_t header;
    e_magik_agx_look_types look;
} magik_command_set_view_transform_agx_look_t;

// ###########################################
// ### 8000 - 8999 Stage - Render settings ###
// ###########################################
typedef struct MAGIK_ALIGN8 magik_command_set_n_geodesic_step_limit_t
{
    magik_command_header_t header;
    uint32_t n_geodesic_step_limit; // Recommended value: 512
} magik_command_set_n_geodesic_step_limit_t;

typedef struct MAGIK_ALIGN8 magik_command_set_n_reflected_limit_t
{
    magik_command_header_t header;
    uint32_t n_reflected_limit; // Recommended value: 9
} magik_command_set_n_reflected_limit_t; 

typedef struct MAGIK_ALIGN8 magik_command_set_x_sample_min_max_t
{
    magik_command_header_t header;
    uint32_t min;
    uint32_t max;
} magik_command_set_x_sample_min_max_t;

typedef struct MAGIK_ALIGN8 magik_command_set_noise_threshold_and_floor_t
{
    magik_command_header_t header;
    float noise_threshold;
    float noise_floor;
} magik_command_set_noise_threshold_and_floor_t;

typedef struct MAGIK_ALIGN8 magik_command_set_ray_pool_capacity_t
{
    magik_command_header_t header;
    uint32_t capacity;
} magik_command_set_ray_pool_capacity_t;

typedef struct MAGIK_ALIGN8 magik_command_set_noise_test_interval_t
{
    magik_command_header_t header;
    uint32_t interval;
} magik_command_set_noise_test_interval_t;

typedef struct MAGIK_ALIGN8 magik_command_set_refill_threshold_t
{
    magik_command_header_t header;
    float threshold;
} magik_command_set_refill_threshold_t;

typedef struct MAGIK_ALIGN8 magik_command_set_sort_entropy_threshold_t
{
    magik_command_header_t header;
    float threshold;
} magik_command_set_sort_entropy_threshold_t;

typedef struct MAGIK_ALIGN8 magik_command_set_queue_entropy_measurement_interval_t
{
    magik_command_header_t header;
    uint32_t interval_in_cycles;
} magik_command_set_queue_entropy_measurement_interval_t;

typedef struct MAGIK_ALIGN8 magik_command_set_morton_leaf_cell_size_t
{
    magik_command_header_t header;
    uint32_t leaf_size; 
} magik_command_set_morton_leaf_cell_size_t;

/**
* @brief The list of all event types Magik can push to the event stream. Whenever the DCC submits a command one of three things can happen. 
* The command could be invalid, for example if a value is outside the safe range, in which case Magik will not apply the command and push 
* a warning or error onto the event stream. The command could be valid and not cause any events. For example the camera position being 
* changed. Lastly, a command could be valid and trigger a response. For example, asking Magik to submit the render framebuffer. 
* Every command the DCC can push onto the command stream has the same header which includes a user handle. Whenever an event is returned in
* response to a specific command the user handle will be included. This allows the DCC to distingush the same event from different commands. 
* For example, if the DCC requested two different AOVs to be send back, those will arrive in the same event struct. The user handle allows 
* the DCC to identify them.
* The event enum range is [20000 - 30000]
*/
typedef enum e_magik_cqs_event_types
{
    // #######################################
    // ### 20000 - 20999 Warnings & Errors ###
    // #######################################
    /**
    * @brief Warnings are triggered by Magik when a potential error was corrected internally. For example, a command issuing values outside 
    * the valid range. 
    */
    MAGIK_EVENT_WARNING = 20000,

    /**
    * @brief Errors are sent by Magik when a situation is not recoverably automatically. In this case the MAGIK_STATUS will be raised 
    * "suspended" and the DCC has to manually attempt to recover. 
    */
    MAGIK_EVENT_ERROR = 20001,



    // ############################
    // ### 21000 - 21999 Memory ###
    // ############################
    /**
    * @brief A generic event which Magik triggers when user provided memory is no longer needed by the API. It returns the user provided handle 
    * such that the DCC can free the allocated memory. 
    */
    MAGIK_EVENT_RELEASE_USER_MEMORY = 21000,



    // ##############################################
    // ### 22000 - 22999 Performance & statistics ###
    // ##############################################
    /**
    * @brief The current manager status and activity. 
    */
    MAGIK_EVENT_STATUS_AND_ACTIVITY_SUBMISSION = 22000,

    /**
    * @brief This event carries with it a significant amount of data. It is highly recommended to read this description to be able to accuractly 
    * interprete the data. 
    * The associated event struct, magik_event_performance_statistics_submission_t, is divided into Timings, Memory, Wavefront paths and Wavefront
    * processed items sub-headers. 
    * 
    * The timings section provides the user with a way to gauge the amount of time each step of Magik's worker cycle takes. It measures the total 
    * time it took to complete one sample as well as the wavefront iteration in particular. Both are provided in milliseconds. 
    * 
    * The memory section is divided between the Command Queue Systems borrow registry and the wavefront state. All memory listed under "total_borrow
    * _registry_X" refers to regions allocated by Magik for the DCC. 
    * Memory under "total_wavefront_" refers to the wavefront's internal state. The wavefront's ray pool is a SOA containing the state of all rays 
    * currently processed by the renderer. Ray states include but are not limited to the wavelength, four position, four momentum, hit data and four
    * vector contraction. The ray pool size is directly controlable by the DCC using the associated command and does not need to follow the render 
    * resolution. The wavefront automatically distributes the available rays across the render image and ensures all pixels finish their work. 
    * The wavefront's film pool stores the accumulated intrinsic spectral irradiance and other data unique to each pixel. Its size is directly tied 
    * to the resolution and ISI bin count. 
    * The queue pool represents the collection of queue's used by Magik to distribute work across kernels within the wavefront. For instance, the 
    * internal "advance" queue is consumed by the kernel responsible for progressing the geodesic. Which, itself, writes to other queues. This way 
    * rays propagate through the state, like a wave. 
    * Lastly, the render framebuffer metric simply measures the size of the final render buffer. 
    * 
    * The paths section provides metrics for measuring the amount of work done by the wavefront over the last iteration. It is vital to understand that
    * Magik advances the entire wavefront state by more than 1 step each worker cycle. That is to say, for every cycle of the worker thread the wavefront
    * may advance N steps, usually 8. 
    *
    * At last the processed section indicates the total number of rays the latest wavefront iteration processed across N steps. These numbers will often 
    * by larger than the ray pool capacity as any one kernel is run for N steps, and may thus process the same ray multiple times. Thus these metrics are
    * to be seen as a cumulative count for all rays, duplicates included, each stage processed. 
    */
    MAGIK_EVENT_PERFORMANCE_STATISTICS_SUBMISSION = 22001,



    // ################################################
    // ### 23000 - 23999 Render framebuffers & AOVs ###
    // ################################################
    /**
    * @brief The event returned when the DCC asked Magik to sent the render framebuffer. 
    */
    MAGIK_EVENT_RENDER_FRAMEBUFFER_SUBMISSION = 23000
} e_magik_cqs_event_types;

typedef struct MAGIK_ALIGN8 magik_event_header_t
{
    uint32_t type; // Event type
    uint32_t size; // Size of the whole struct, including the header
    uint64_t user_handle; // The same user handle as the command which caused the event had. 
} magik_event_header_t;

// #######################################
// ### 20000 - 20999 Warnings & Errors ###
// #######################################
typedef struct MAGIK_ALIGN8 magik_event_warning_t
{
    magik_event_header_t header;
    e_magik_result_types warning_type;
    magik_command_header_t command_header;
} magik_event_warning_t;

typedef struct MAGIK_ALIGN8 magik_event_error_t
{
    magik_event_header_t header;
    e_magik_result_types error_type;
    magik_command_header_t command_header;
} magik_event_error_t;

// ############################
// ### 21000 - 21999 Memory ###
// ############################
typedef struct MAGIK_ALIGN8 magik_event_release_user_memory_t
{
    magik_event_header_t header;
    void* _data;
} magik_event_release_user_memory_t;

// ##############################################
// ### 22000 - 22999 Performance & statistics ###
// ##############################################
typedef struct MAGIK_ALIGN8 magik_event_status_and_activity_submission_t
{
    magik_event_header_t header;
    e_magik_activity_types activity;
    e_magik_manager_status_types status;
    e_magik_result_types status_reason;
} magik_event_status_and_activity_submission_t;

typedef struct MAGIK_ALIGN8 magik_event_performance_statistics_submission_t
{
    magik_event_header_t header;

    // Timings
    float latest_total_ms;
    float latest_wavefront_ms;

    // Memory
    uint64_t total_borrow_registry_host; // Amount of CPU (host - RAM) memory in bytes
    uint64_t total_borrow_registry_device; // Amount of GPU (device) memory in bytes
    uint64_t total_borrow_registry_pinned; // Amount of CUDA pinned (paged) memory in bytes
    uint64_t total_borrow_registry_unified; // Amount of CUDA unified (CPU - GPU accessable) memory in bytes
    uint64_t total_wavefront_ray_pool; // Total size of the wavefront ray pool, that is the state of rays such as their momentum, position or wavelength, in bytes
    uint64_t total_wavefront_film_pool; // Total size of the film pool, x sample, intrinsic spectral irradiance, in bytes
    uint64_t total_wavefront_queue_pool; // Total size of the various internal queue's in bytes 
    uint64_t total_render_framebuffer; // Size of the final render buffer in bytes

    // Paths
    uint32_t paths_in_flight; // Number of rays currently procssed by the wavefront
    uint32_t paths_started; // How many paths have been added in the latest wavefront iteration
    uint32_t paths_finished; // Number of rays put on the free queue latest wavefront iteration
    uint32_t slots_retired; // Number of rays which were retried from the free queue 

    // Procssed items
    uint32_t work_items_processed; // Cumulative number of ray's processed by the work assignment kernel
    uint32_t lens_items_processed; // Cumulative number of ray's processed by the lens kernels 
    uint32_t initial_conditions_processed; // Cumulative number of ray's processed by the initial conditions kernel
    uint32_t advance_items_processed; // Cumulative number of ray's processed by the kernel responsible for advancing the geodesic
    uint32_t intersect_items_processed; // Cumulative number of ray's processed by the intersection kernel
    uint32_t bxdf_items_processed; // Cumulative number of ray's processed by the bxdf kernel
    uint32_t redistribute_items_processed; // Cumulative number of ray's processed by the redistribution kernel 
} magik_event_performance_statistics_submission_t;

// ################################################
// ### 23000 - 23999 Render framebuffers & AOVs ###
// ################################################
typedef struct MAGIK_ALIGN8 magik_event_render_framebuffer_submission_t
{
    magik_event_header_t header;
    uint64_t session_handle;
    uint64_t x_resolution;
    uint64_t y_resolution;
    uint64_t channels;
    uint64_t data_size;
    const void* _data; // For now this data is always a float pointer
    uint32_t memory_type; // True type is e_magik_cqs_memory_types
} magik_event_render_framebuffer_submission_t;

typedef struct magik_cqs_event_union_t
{
    e_magik_cqs_event_types type;
    size_t playhead;
    size_t offset;

    union
    {
        // #######################################
        // ### 20000 - 20999 Warnings & Errors ###
        // #######################################
        magik_event_warning_t magik_event_warning;
        magik_event_error_t magik_event_error;

        // ############################
        // ### 21000 - 21999 Memory ###
        // ############################
        magik_event_release_user_memory_t magik_event_release_user_memory;

        // ##############################################
        // ### 22000 - 22999 Performance & statistics ###
        // ##############################################
        magik_event_status_and_activity_submission_t magik_event_status_and_activity_submission;
        magik_event_performance_statistics_submission_t magik_event_performance_statistics_submission;

        // ################################################
        // ### 23000 - 23999 Render framebuffers & AOVs ###
        // ################################################
        magik_event_render_framebuffer_submission_t magik_event_render_framebuffer_submission;
    } U;
} magik_cqs_event_union_t;

/**
* @brief This function should be used when creating the event union since it sets initial internal state. 
*/
MAGIK_API magik_cqs_event_union_t magik_make_event_union();

/**
* @brief An SDL-Style function which allows the DCC to loop over the event stream and switch on specific events. The function returns 
* "true" as long as there are events left and puts the current event into the union. This function is the only way for the DCC to 
* extract elements from the event stream ! 
* The function returns false if any of the provided pointers are invalid and, if the result is valid, a result type. 
*/
MAGIK_API bool magik_cqs_poll_events(magik_render_manager_t manager, magik_cqs_event_union_t* event_union, e_magik_result_types* result);

/**
* @brief Pushes a command to the command buffer.
*  
* @param [in] manager Previously initialized Magik render manager
* @param [in] command Dedicated struct which includes the command type itself.  
* 
* @return MAGIK_RESULT_SUCCESS, MAGIK_ERROR_INVALID_COMMAND, MAGIK_ERROR_PACKED_COMMAND_NOT_ALLIGNED, 
* MAGIK_ERROR_INVALID_POINTER
*/
MAGIK_API e_magik_result_types magik_cqs_push_command(magik_render_manager_t manager, const void* command);

/**
* @brief Swaps the front and back command buffers with the worker thread. 
* 
* @param [in] manager Previously initialized Magik render manager
* 
* @return true if the dispatch was successful, false otherwise. 
* 
* @warning  Dispatching the command buffer can "fail". The worker thread may not have finished consuming the back buffer in which case 
* this function will not do anything. Do note, returning "false" does not mean an error occured ! But merely that the worker thread was 
* not ready. 
* The system is designed to handle this case and allow the user to continue writing to the front buffer over the next DCC cycle. So 
* commands can accumulate over multiple cycles. If this happens the function returns false. 
*/
MAGIK_API e_magik_result_types magik_cqs_dispatch_command_buffer(magik_render_manager_t manager, bool* is_dispatched);



#ifdef __cplusplus
}
#endif

#endif
