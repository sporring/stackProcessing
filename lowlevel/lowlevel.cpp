#include <cstdint>
#include <limits>
#include <mutex>
#include <fftw3.h>
#include <tiffio.h>
#include <string.h>
#if !defined(_WIN32)
#include <strings.h>
#endif

#if defined(_WIN32)
#define SP_LOWLEVEL_API __declspec(dllexport)
#else
#define SP_LOWLEVEL_API
#endif

static std::mutex fftwf_planner_mutex;

typedef struct sp_tiff_info {
    uint32_t width;
    uint32_t height;
    uint32_t rows_per_strip;
    uint32_t strips;
    uint16_t bits_per_sample;
    uint16_t sample_format;
    uint16_t samples_per_pixel;
    uint16_t planar_config;
    uint16_t compression;
    int32_t is_tiled;
    int32_t is_byte_swapped;
    uint64_t page_bytes;
    uint64_t raw_page_bytes;
} sp_tiff_info;

enum {
    SP_TIFF_OK = 0,
    SP_TIFF_OPEN_FAILED = -1,
    SP_TIFF_MISSING_FIELD = -2,
    SP_TIFF_UNSUPPORTED_LAYOUT = -3,
    SP_TIFF_BUFFER_TOO_SMALL = -4,
    SP_TIFF_IO_FAILED = -5,
    SP_TIFF_SIZE_OVERFLOW = -6
};

static int read_info_from_open_tiff(TIFF *tif, sp_tiff_info *info) {
    uint16_t sample_format = SAMPLEFORMAT_UINT;
    uint16_t samples_per_pixel = 1;
    uint16_t planar_config = PLANARCONFIG_CONTIG;
    uint16_t compression = COMPRESSION_NONE;
    uint32_t rows_per_strip = 0;
    uint64_t raw_page_bytes = 0;

    memset(info, 0, sizeof(*info));

    if (!TIFFGetField(tif, TIFFTAG_IMAGEWIDTH, &info->width) ||
        !TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &info->height) ||
        !TIFFGetField(tif, TIFFTAG_BITSPERSAMPLE, &info->bits_per_sample)) {
        return SP_TIFF_MISSING_FIELD;
    }

    TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLEFORMAT, &sample_format);
    TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLESPERPIXEL, &samples_per_pixel);
    TIFFGetFieldDefaulted(tif, TIFFTAG_PLANARCONFIG, &planar_config);
    TIFFGetFieldDefaulted(tif, TIFFTAG_COMPRESSION, &compression);
    TIFFGetFieldDefaulted(tif, TIFFTAG_ROWSPERSTRIP, &rows_per_strip);

    info->sample_format = sample_format;
    info->samples_per_pixel = samples_per_pixel;
    info->planar_config = planar_config;
    info->compression = compression;
    info->rows_per_strip = rows_per_strip;
    info->strips = TIFFNumberOfStrips(tif);
    info->is_tiled = TIFFIsTiled(tif);
    info->is_byte_swapped = TIFFIsByteSwapped(tif);

    if (info->width == 0 || info->height == 0 || info->bits_per_sample == 0 ||
        info->samples_per_pixel == 0 || info->bits_per_sample % 8 != 0 ||
        info->is_tiled || info->planar_config != PLANARCONFIG_CONTIG) {
        return SP_TIFF_UNSUPPORTED_LAYOUT;
    }

    uint64_t bytes_per_pixel = ((uint64_t)info->bits_per_sample / 8u) * (uint64_t)info->samples_per_pixel;
    if (bytes_per_pixel == 0 ||
        info->width > UINT64_MAX / bytes_per_pixel ||
        (uint64_t)info->width * bytes_per_pixel > UINT64_MAX / (uint64_t)info->height) {
        return SP_TIFF_SIZE_OVERFLOW;
    }

    info->page_bytes = (uint64_t)info->width * (uint64_t)info->height * bytes_per_pixel;

    for (uint32_t strip = 0; strip < info->strips; strip++) {
        uint64_t strip_size = TIFFRawStripSize64(tif, strip);
        if (strip_size == UINT64_MAX || raw_page_bytes > UINT64_MAX - strip_size) {
            return SP_TIFF_SIZE_OVERFLOW;
        }
        raw_page_bytes += strip_size;
    }

    info->raw_page_bytes = raw_page_bytes;
    return SP_TIFF_OK;
}

static int select_tiff_directory(TIFF *tif, uint32_t page_index) {
    if (page_index > (uint32_t)std::numeric_limits<tdir_t>::max()) {
        return SP_TIFF_SIZE_OVERFLOW;
    }

    return TIFFSetDirectory(tif, (tdir_t)page_index) ? SP_TIFF_OK : SP_TIFF_IO_FAILED;
}

static int read_raw_page_from_open_tiff(
    TIFF *tif,
    uint8_t *buffer,
    size_t buffer_offset,
    size_t capacity,
    uint64_t *bytes_read) {

    sp_tiff_info info;
    uint64_t offset = 0;

    int result = read_info_from_open_tiff(tif, &info);
    if (result != SP_TIFF_OK) {
        return result;
    }
    if ((uint64_t)buffer_offset > (uint64_t)capacity ||
        (uint64_t)capacity - (uint64_t)buffer_offset < info.raw_page_bytes) {
        return SP_TIFF_BUFFER_TOO_SMALL;
    }

    for (uint32_t strip = 0; strip < info.strips; strip++) {
        uint64_t strip_size_64 = TIFFRawStripSize64(tif, strip);
        if (strip_size_64 > (uint64_t)((tmsize_t)-1)) {
            return SP_TIFF_SIZE_OVERFLOW;
        }

        tmsize_t strip_size = (tmsize_t)strip_size_64;
        tmsize_t got = TIFFReadRawStrip(tif, strip, buffer + buffer_offset + offset, strip_size);
        if (got != strip_size) {
            return SP_TIFF_IO_FAILED;
        }
        offset += strip_size_64;
    }

    *bytes_read = offset;
    return SP_TIFF_OK;
}

static int read_decoded_page_from_open_tiff(
    TIFF *tif,
    uint8_t *buffer,
    size_t buffer_offset,
    size_t capacity,
    uint64_t *bytes_read) {

    sp_tiff_info info;
    uint64_t offset = 0;

    int result = read_info_from_open_tiff(tif, &info);
    if (result != SP_TIFF_OK) {
        return result;
    }
    if (info.is_tiled || info.planar_config != PLANARCONFIG_CONTIG) {
        return SP_TIFF_UNSUPPORTED_LAYOUT;
    }
    if ((uint64_t)buffer_offset > (uint64_t)capacity ||
        (uint64_t)capacity - (uint64_t)buffer_offset < info.page_bytes) {
        return SP_TIFF_BUFFER_TOO_SMALL;
    }

    tmsize_t strip_size = TIFFStripSize(tif);
    if (strip_size <= 0) {
        return SP_TIFF_IO_FAILED;
    }

    for (uint32_t strip = 0; strip < info.strips; strip++) {
        uint64_t remaining = info.page_bytes - offset;
        tmsize_t requested =
            remaining > (uint64_t)strip_size
                ? strip_size
                : (tmsize_t)remaining;

        if (requested <= 0) {
            return SP_TIFF_IO_FAILED;
        }

        tmsize_t got = TIFFReadEncodedStrip(tif, strip, buffer + buffer_offset + offset, requested);
        if (got < 0 || (uint64_t)got > remaining) {
            return SP_TIFF_IO_FAILED;
        }

        offset += (uint64_t)got;
    }

    if (offset != info.page_bytes) {
        return SP_TIFF_IO_FAILED;
    }

    *bytes_read = offset;
    return SP_TIFF_OK;
}

static int path_uses_bigtiff_extension(const char *path) {
    if (path == nullptr) {
        return 0;
    }
    const char *dot = strrchr(path, '.');
    if (dot == nullptr) {
        return 0;
    }

#if defined(_WIN32)
    return _stricmp(dot, ".btf") == 0 || _stricmp(dot, ".bigtiff") == 0;
#else
    return strcasecmp(dot, ".btf") == 0 || strcasecmp(dot, ".bigtiff") == 0;
#endif
}

static TIFF *open_tiff_for_write(const char *path, int opposite_byte_order) {
    const int bigtiff = path_uses_bigtiff_extension(path);
    const char *mode = bigtiff ? "w8" : "w";

    if (opposite_byte_order) {
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
        mode = bigtiff ? "w8l" : "wl";
#else
        mode = bigtiff ? "w8b" : "wb";
#endif
    }

    return TIFFOpen(path, mode);
}

static void scale_complex_buffer(float* interleaved, int complex_count, float scale)
{
    const int value_count = 2 * complex_count;
    for (int i = 0; i < value_count; ++i) {
        interleaved[i] *= scale;
    }
}

static int fftwf_complex_xy_inplace(float* interleaved, int width, int height, int inverse)
{
    if (interleaved == nullptr || width <= 0 || height <= 0) {
        return 1;
    }

    fftwf_complex* data = reinterpret_cast<fftwf_complex*>(interleaved);
    const int sign = inverse ? FFTW_BACKWARD : FFTW_FORWARD;
    fftwf_plan plan = nullptr;
    {
        std::lock_guard<std::mutex> lock(fftwf_planner_mutex);
        plan = fftwf_plan_dft_2d(height, width, data, data, sign, FFTW_ESTIMATE);
    }

    if (plan == nullptr) {
        return 2;
    }

    fftwf_execute(plan);
    fftwf_destroy_plan(plan);

    if (inverse) {
        scale_complex_buffer(interleaved, width * height, 1.0f / static_cast<float>(width * height));
    }

    return 0;
}

static int fftwf_real_xy_to_complex(float* real, float* interleaved, int width, int height)
{
    if (real == nullptr || interleaved == nullptr || width <= 0 || height <= 0) {
        return 1;
    }

    fftwf_complex* output = reinterpret_cast<fftwf_complex*>(interleaved);
    fftwf_plan plan = nullptr;
    {
        std::lock_guard<std::mutex> lock(fftwf_planner_mutex);
        plan = fftwf_plan_dft_r2c_2d(height, width, real, output, FFTW_ESTIMATE);
    }

    if (plan == nullptr) {
        return 2;
    }

    fftwf_execute(plan);
    fftwf_destroy_plan(plan);
    return 0;
}

struct FftwfRealXYPlan {
    fftwf_plan plan = nullptr;
    int width = 0;
    int height = 0;
};

static FftwfRealXYPlan* fftwf_real_xy_plan_create(float* real, float* interleaved, int width, int height)
{
    if (real == nullptr || interleaved == nullptr || width <= 0 || height <= 0) {
        return nullptr;
    }

    fftwf_complex* output = reinterpret_cast<fftwf_complex*>(interleaved);
    fftwf_plan plan = nullptr;
    {
        std::lock_guard<std::mutex> lock(fftwf_planner_mutex);
        plan = fftwf_plan_dft_r2c_2d(height, width, real, output, FFTW_ESTIMATE);
    }

    if (plan == nullptr) {
        return nullptr;
    }

    auto* wrapper = new FftwfRealXYPlan();
    wrapper->plan = plan;
    wrapper->width = width;
    wrapper->height = height;
    return wrapper;
}

static int fftwf_real_xy_plan_execute(FftwfRealXYPlan* wrapper, float* real, float* interleaved)
{
    if (wrapper == nullptr || wrapper->plan == nullptr || real == nullptr || interleaved == nullptr) {
        return 1;
    }

    fftwf_complex* output = reinterpret_cast<fftwf_complex*>(interleaved);
    fftwf_execute_dft_r2c(wrapper->plan, real, output);
    return 0;
}

static void fftwf_real_xy_plan_destroy(FftwfRealXYPlan* wrapper)
{
    if (wrapper == nullptr) {
        return;
    }

    if (wrapper->plan != nullptr) {
        fftwf_destroy_plan(wrapper->plan);
    }

    delete wrapper;
}

struct FftwfComplexXYToRealPlan {
    fftwf_plan plan = nullptr;
    int width = 0;
    int height = 0;
};

static FftwfComplexXYToRealPlan* fftwf_complex_xy_to_real_plan_create(float* interleaved, float* real, int width, int height)
{
    if (interleaved == nullptr || real == nullptr || width <= 0 || height <= 0) {
        return nullptr;
    }

    fftwf_complex* input = reinterpret_cast<fftwf_complex*>(interleaved);
    fftwf_plan plan = nullptr;
    {
        std::lock_guard<std::mutex> lock(fftwf_planner_mutex);
        plan = fftwf_plan_dft_c2r_2d(height, width, input, real, FFTW_ESTIMATE);
    }

    if (plan == nullptr) {
        return nullptr;
    }

    auto* wrapper = new FftwfComplexXYToRealPlan();
    wrapper->plan = plan;
    wrapper->width = width;
    wrapper->height = height;
    return wrapper;
}

static int fftwf_complex_xy_to_real_plan_execute(FftwfComplexXYToRealPlan* wrapper, float* interleaved, float* real)
{
    if (wrapper == nullptr || wrapper->plan == nullptr || interleaved == nullptr || real == nullptr) {
        return 1;
    }

    fftwf_complex* input = reinterpret_cast<fftwf_complex*>(interleaved);
    fftwf_execute_dft_c2r(wrapper->plan, input, real);

    const float scale = 1.0f / static_cast<float>(wrapper->width * wrapper->height);
    const int count = wrapper->width * wrapper->height;
    for (int i = 0; i < count; ++i) {
        real[i] *= scale;
    }

    return 0;
}

static void fftwf_complex_xy_to_real_plan_destroy(FftwfComplexXYToRealPlan* wrapper)
{
    if (wrapper == nullptr) {
        return;
    }

    if (wrapper->plan != nullptr) {
        fftwf_destroy_plan(wrapper->plan);
    }

    delete wrapper;
}

struct FftwfComplexXYPlan {
    fftwf_plan plan = nullptr;
    int width = 0;
    int height = 0;
    int inverse = 0;
};

static FftwfComplexXYPlan* fftwf_complex_xy_plan_create(float* interleaved, int width, int height, int inverse)
{
    if (interleaved == nullptr || width <= 0 || height <= 0) {
        return nullptr;
    }

    fftwf_complex* data = reinterpret_cast<fftwf_complex*>(interleaved);
    const int sign = inverse ? FFTW_BACKWARD : FFTW_FORWARD;
    fftwf_plan plan = nullptr;
    {
        std::lock_guard<std::mutex> lock(fftwf_planner_mutex);
        plan = fftwf_plan_dft_2d(height, width, data, data, sign, FFTW_ESTIMATE);
    }

    if (plan == nullptr) {
        return nullptr;
    }

    auto* wrapper = new FftwfComplexXYPlan();
    wrapper->plan = plan;
    wrapper->width = width;
    wrapper->height = height;
    wrapper->inverse = inverse ? 1 : 0;
    return wrapper;
}

static int fftwf_complex_xy_plan_execute(FftwfComplexXYPlan* wrapper, float* interleaved)
{
    if (wrapper == nullptr || wrapper->plan == nullptr || interleaved == nullptr) {
        return 1;
    }

    auto* data = reinterpret_cast<fftwf_complex*>(interleaved);
    fftwf_execute_dft(wrapper->plan, data, data);

    if (wrapper->inverse) {
        scale_complex_buffer(interleaved, wrapper->width * wrapper->height, 1.0f / static_cast<float>(wrapper->width * wrapper->height));
    }

    return 0;
}

static void fftwf_complex_xy_plan_destroy(FftwfComplexXYPlan* wrapper)
{
    if (wrapper == nullptr) {
        return;
    }

    if (wrapper->plan != nullptr) {
        fftwf_destroy_plan(wrapper->plan);
    }

    delete wrapper;
}

static int fftwf_complex_z_inplace(float* interleaved, int width, int height, int depth, int inverse)
{
    if (interleaved == nullptr || width <= 0 || height <= 0 || depth <= 0) {
        return 1;
    }

    const int plane = width * height;
    fftwf_complex* data = reinterpret_cast<fftwf_complex*>(interleaved);
    int n[] = { depth };
    const int sign = inverse ? FFTW_BACKWARD : FFTW_FORWARD;

    fftwf_plan plan = nullptr;
    {
        std::lock_guard<std::mutex> lock(fftwf_planner_mutex);
        plan =
            fftwf_plan_many_dft(
                1,
                n,
                plane,
                data,
                nullptr,
                plane,
                1,
                data,
                nullptr,
                plane,
                1,
                sign,
                FFTW_ESTIMATE);
    }

    if (plan == nullptr) {
        return 2;
    }

    fftwf_execute(plan);
    fftwf_destroy_plan(plan);

    if (inverse) {
        scale_complex_buffer(interleaved, plane * depth, 1.0f / static_cast<float>(depth));
    }

    return 0;
}

static int fftwf_real_z_to_complex(float* real, float* interleaved, int width, int height, int depth)
{
    if (real == nullptr || interleaved == nullptr || width <= 0 || height <= 0 || depth <= 0) {
        return 1;
    }

    const int plane = width * height;
    fftwf_complex* output = reinterpret_cast<fftwf_complex*>(interleaved);
    int n[] = { depth };

    fftwf_plan plan = nullptr;
    {
        std::lock_guard<std::mutex> lock(fftwf_planner_mutex);
        plan =
            fftwf_plan_many_dft_r2c(
                1,
                n,
                plane,
                real,
                nullptr,
                plane,
                1,
                output,
                nullptr,
                plane,
                1,
                FFTW_ESTIMATE);
    }

    if (plan == nullptr) {
        return 2;
    }

    fftwf_execute(plan);
    fftwf_destroy_plan(plan);
    return 0;
}

struct FftwfComplexZPlan {
    fftwf_plan plan = nullptr;
    int width = 0;
    int height = 0;
    int depth = 0;
    int inverse = 0;
};

static FftwfComplexZPlan* fftwf_complex_z_plan_create(float* interleaved, int width, int height, int depth, int inverse)
{
    if (interleaved == nullptr || width <= 0 || height <= 0 || depth <= 0) {
        return nullptr;
    }

    const int plane = width * height;
    fftwf_complex* data = reinterpret_cast<fftwf_complex*>(interleaved);
    int n[] = { depth };
    const int sign = inverse ? FFTW_BACKWARD : FFTW_FORWARD;
    fftwf_plan plan = nullptr;
    {
        std::lock_guard<std::mutex> lock(fftwf_planner_mutex);
        plan =
            fftwf_plan_many_dft(
                1,
                n,
                plane,
                data,
                nullptr,
                plane,
                1,
                data,
                nullptr,
                plane,
                1,
                sign,
                FFTW_ESTIMATE);
    }

    if (plan == nullptr) {
        return nullptr;
    }

    auto* wrapper = new FftwfComplexZPlan();
    wrapper->plan = plan;
    wrapper->width = width;
    wrapper->height = height;
    wrapper->depth = depth;
    wrapper->inverse = inverse ? 1 : 0;
    return wrapper;
}

static int fftwf_complex_z_plan_execute(FftwfComplexZPlan* wrapper, float* interleaved)
{
    if (wrapper == nullptr || wrapper->plan == nullptr || interleaved == nullptr) {
        return 1;
    }

    auto* data = reinterpret_cast<fftwf_complex*>(interleaved);
    fftwf_execute_dft(wrapper->plan, data, data);

    if (wrapper->inverse) {
        scale_complex_buffer(interleaved, wrapper->width * wrapper->height * wrapper->depth, 1.0f / static_cast<float>(wrapper->depth));
    }

    return 0;
}

static void fftwf_complex_z_plan_destroy(FftwfComplexZPlan* wrapper)
{
    if (wrapper == nullptr) {
        return;
    }

    if (wrapper->plan != nullptr) {
        fftwf_destroy_plan(wrapper->plan);
    }

    delete wrapper;
}

static int fftwf_complex_3d_inplace(float* interleaved, int width, int height, int depth, int inverse)
{
    if (interleaved == nullptr || width <= 0 || height <= 0 || depth <= 0) {
        return 1;
    }

    fftwf_complex* data = reinterpret_cast<fftwf_complex*>(interleaved);
    const int sign = inverse ? FFTW_BACKWARD : FFTW_FORWARD;
    fftwf_plan plan = nullptr;
    {
        std::lock_guard<std::mutex> lock(fftwf_planner_mutex);
        plan = fftwf_plan_dft_3d(depth, height, width, data, data, sign, FFTW_ESTIMATE);
    }

    if (plan == nullptr) {
        return 2;
    }

    fftwf_execute(plan);
    fftwf_destroy_plan(plan);

    if (inverse) {
        scale_complex_buffer(interleaved, width * height * depth, 1.0f / static_cast<float>(width * height * depth));
    }

    return 0;
}

static int fftwf_real_3d_to_complex(float* real, float* interleaved, int width, int height, int depth)
{
    if (real == nullptr || interleaved == nullptr || width <= 0 || height <= 0 || depth <= 0) {
        return 1;
    }

    fftwf_complex* output = reinterpret_cast<fftwf_complex*>(interleaved);
    fftwf_plan plan = nullptr;
    {
        std::lock_guard<std::mutex> lock(fftwf_planner_mutex);
        plan = fftwf_plan_dft_r2c_3d(depth, height, width, real, output, FFTW_ESTIMATE);
    }

    if (plan == nullptr) {
        return 2;
    }

    fftwf_execute(plan);
    fftwf_destroy_plan(plan);
    return 0;
}

extern "C" {

SP_LOWLEVEL_API int sp_tiff_read_info(const char *path, sp_tiff_info *info) {
    if (path == nullptr || info == nullptr) {
        return SP_TIFF_MISSING_FIELD;
    }

    TIFF *tif = TIFFOpen(path, "r");
    if (tif == nullptr) {
        return SP_TIFF_OPEN_FAILED;
    }

    int result = read_info_from_open_tiff(tif, info);
    TIFFClose(tif);
    return result;
}

SP_LOWLEVEL_API int sp_tiff_read_info_page(const char *path, uint32_t page_index, sp_tiff_info *info) {
    if (path == nullptr || info == nullptr) {
        return SP_TIFF_MISSING_FIELD;
    }

    TIFF *tif = TIFFOpen(path, "r");
    if (tif == nullptr) {
        return SP_TIFF_OPEN_FAILED;
    }

    int result = select_tiff_directory(tif, page_index);
    if (result == SP_TIFF_OK) {
        result = read_info_from_open_tiff(tif, info);
    }

    TIFFClose(tif);
    return result;
}

SP_LOWLEVEL_API int sp_tiff_count_directories(const char *path, uint32_t *count) {
    if (path == nullptr || count == nullptr) {
        return SP_TIFF_MISSING_FIELD;
    }

    *count = 0;
    TIFF *tif = TIFFOpen(path, "r");
    if (tif == nullptr) {
        return SP_TIFF_OPEN_FAILED;
    }

    uint32_t n = 0;
    do {
        if (n == UINT32_MAX) {
            TIFFClose(tif);
            return SP_TIFF_SIZE_OVERFLOW;
        }
        n++;
    } while (TIFFReadDirectory(tif));

    TIFFClose(tif);
    if (n == 0) {
        return SP_TIFF_IO_FAILED;
    }

    *count = n;
    return SP_TIFF_OK;
}

SP_LOWLEVEL_API int sp_tiff_read_raw_page_into(
    const char *path,
    uint8_t *buffer,
    size_t buffer_offset,
    size_t capacity,
    uint64_t *bytes_read) {

    if (bytes_read != nullptr) {
        *bytes_read = 0;
    }
    if (path == nullptr || buffer == nullptr || bytes_read == nullptr) {
        return SP_TIFF_MISSING_FIELD;
    }

    TIFF *tif = TIFFOpen(path, "r");
    if (tif == nullptr) {
        return SP_TIFF_OPEN_FAILED;
    }

    int result = read_raw_page_from_open_tiff(tif, buffer, buffer_offset, capacity, bytes_read);
    TIFFClose(tif);
    return result;
}

SP_LOWLEVEL_API int sp_tiff_read_raw_page(const char *path, uint8_t *buffer, size_t capacity, uint64_t *bytes_read) {
    return sp_tiff_read_raw_page_into(path, buffer, 0, capacity, bytes_read);
}

SP_LOWLEVEL_API int sp_tiff_read_raw_page_into_page(
    const char *path,
    uint32_t page_index,
    uint8_t *buffer,
    size_t buffer_offset,
    size_t capacity,
    uint64_t *bytes_read) {

    if (bytes_read != nullptr) {
        *bytes_read = 0;
    }
    if (path == nullptr || buffer == nullptr || bytes_read == nullptr) {
        return SP_TIFF_MISSING_FIELD;
    }

    TIFF *tif = TIFFOpen(path, "r");
    if (tif == nullptr) {
        return SP_TIFF_OPEN_FAILED;
    }

    int result = select_tiff_directory(tif, page_index);
    if (result == SP_TIFF_OK) {
        result = read_raw_page_from_open_tiff(tif, buffer, buffer_offset, capacity, bytes_read);
    }

    TIFFClose(tif);
    return result;
}

SP_LOWLEVEL_API int sp_tiff_read_decoded_page_into(
    const char *path,
    uint8_t *buffer,
    size_t buffer_offset,
    size_t capacity,
    uint64_t *bytes_read) {

    if (bytes_read != nullptr) {
        *bytes_read = 0;
    }
    if (path == nullptr || buffer == nullptr || bytes_read == nullptr) {
        return SP_TIFF_MISSING_FIELD;
    }

    TIFF *tif = TIFFOpen(path, "r");
    if (tif == nullptr) {
        return SP_TIFF_OPEN_FAILED;
    }

    int result = read_decoded_page_from_open_tiff(tif, buffer, buffer_offset, capacity, bytes_read);
    TIFFClose(tif);
    return result;
}

SP_LOWLEVEL_API int sp_tiff_read_decoded_page_into_page(
    const char *path,
    uint32_t page_index,
    uint8_t *buffer,
    size_t buffer_offset,
    size_t capacity,
    uint64_t *bytes_read) {

    if (bytes_read != nullptr) {
        *bytes_read = 0;
    }
    if (path == nullptr || buffer == nullptr || bytes_read == nullptr) {
        return SP_TIFF_MISSING_FIELD;
    }

    TIFF *tif = TIFFOpen(path, "r");
    if (tif == nullptr) {
        return SP_TIFF_OPEN_FAILED;
    }

    int result = select_tiff_directory(tif, page_index);
    if (result == SP_TIFF_OK) {
        result = read_decoded_page_from_open_tiff(tif, buffer, buffer_offset, capacity, bytes_read);
    }

    TIFFClose(tif);
    return result;
}

static int write_raw_page_with_samples(
    const char *path,
    const uint8_t *buffer,
    size_t count,
    uint32_t width,
    uint32_t height,
    uint16_t bits_per_sample,
    uint16_t sample_format,
    uint16_t samples_per_pixel) {

    if (path == nullptr || buffer == nullptr || width == 0 || height == 0 ||
        bits_per_sample == 0 || samples_per_pixel == 0) {
        return SP_TIFF_MISSING_FIELD;
    }
    if ((uint64_t)count > (uint64_t)((tmsize_t)-1)) {
        return SP_TIFF_SIZE_OVERFLOW;
    }

    TIFF *tif = open_tiff_for_write(path, 0);
    if (tif == nullptr) {
        return SP_TIFF_OPEN_FAILED;
    }

    uint16_t photometric =
        (samples_per_pixel == 3 && bits_per_sample == 8 && sample_format == SAMPLEFORMAT_UINT)
            ? PHOTOMETRIC_RGB
            : PHOTOMETRIC_MINISBLACK;

    int ok =
        TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, width) &&
        TIFFSetField(tif, TIFFTAG_IMAGELENGTH, height) &&
        TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, samples_per_pixel) &&
        TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, bits_per_sample) &&
        TIFFSetField(tif, TIFFTAG_SAMPLEFORMAT, sample_format) &&
        TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, photometric) &&
        TIFFSetField(tif, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG) &&
        TIFFSetField(tif, TIFFTAG_ROWSPERSTRIP, height) &&
        TIFFSetField(tif, TIFFTAG_COMPRESSION, COMPRESSION_NONE);

    if (ok && samples_per_pixel > 1 && photometric != PHOTOMETRIC_RGB) {
        uint16_t extra_sample = EXTRASAMPLE_UNSPECIFIED;
        ok = TIFFSetField(tif, TIFFTAG_EXTRASAMPLES, samples_per_pixel - 1, &extra_sample);
    }

    if (!ok) {
        TIFFClose(tif);
        return SP_TIFF_MISSING_FIELD;
    }

    tmsize_t written = TIFFWriteRawStrip(tif, 0, (void *)buffer, (tmsize_t)count);
    if (written != (tmsize_t)count) {
        TIFFClose(tif);
        return SP_TIFF_IO_FAILED;
    }

    TIFFClose(tif);
    return SP_TIFF_OK;
}

static int write_encoded_page_with_samples(
    const char *path,
    const uint8_t *buffer,
    size_t count,
    uint32_t width,
    uint32_t height,
    uint16_t bits_per_sample,
    uint16_t sample_format,
    uint16_t samples_per_pixel,
    uint16_t compression,
    int opposite_byte_order) {

    if (path == nullptr || buffer == nullptr || width == 0 || height == 0 ||
        bits_per_sample == 0 || samples_per_pixel == 0) {
        return SP_TIFF_MISSING_FIELD;
    }
    if ((uint64_t)count > (uint64_t)((tmsize_t)-1)) {
        return SP_TIFF_SIZE_OVERFLOW;
    }

    TIFF *tif = open_tiff_for_write(path, opposite_byte_order);
    if (tif == nullptr) {
        return SP_TIFF_OPEN_FAILED;
    }

    uint16_t photometric =
        (samples_per_pixel == 3 && bits_per_sample == 8 && sample_format == SAMPLEFORMAT_UINT)
            ? PHOTOMETRIC_RGB
            : PHOTOMETRIC_MINISBLACK;

    int ok =
        TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, width) &&
        TIFFSetField(tif, TIFFTAG_IMAGELENGTH, height) &&
        TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, samples_per_pixel) &&
        TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, bits_per_sample) &&
        TIFFSetField(tif, TIFFTAG_SAMPLEFORMAT, sample_format) &&
        TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, photometric) &&
        TIFFSetField(tif, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG) &&
        TIFFSetField(tif, TIFFTAG_ROWSPERSTRIP, height) &&
        TIFFSetField(tif, TIFFTAG_COMPRESSION, compression);

    if (ok && samples_per_pixel > 1 && photometric != PHOTOMETRIC_RGB) {
        uint16_t extra_sample = EXTRASAMPLE_UNSPECIFIED;
        ok = TIFFSetField(tif, TIFFTAG_EXTRASAMPLES, samples_per_pixel - 1, &extra_sample);
    }

    if (!ok) {
        TIFFClose(tif);
        return SP_TIFF_MISSING_FIELD;
    }

    tmsize_t written = TIFFWriteEncodedStrip(tif, 0, (void *)buffer, (tmsize_t)count);
    if (written < 0) {
        TIFFClose(tif);
        return SP_TIFF_IO_FAILED;
    }

    TIFFClose(tif);
    return SP_TIFF_OK;
}

SP_LOWLEVEL_API int sp_tiff_write_raw_page(
    const char *path,
    const uint8_t *buffer,
    size_t count,
    uint32_t width,
    uint32_t height,
    uint16_t bits_per_sample,
    uint16_t sample_format) {

    return write_raw_page_with_samples(path, buffer, count, width, height, bits_per_sample, sample_format, 1);
}

SP_LOWLEVEL_API int sp_tiff_write_raw_page_from(
    const char *path,
    const uint8_t *buffer,
    size_t buffer_offset,
    size_t count,
    size_t capacity,
    uint32_t width,
    uint32_t height,
    uint16_t bits_per_sample,
    uint16_t sample_format) {

    if (buffer_offset > capacity || capacity - buffer_offset < count) {
        return SP_TIFF_BUFFER_TOO_SMALL;
    }

    return sp_tiff_write_raw_page(
        path,
        buffer + buffer_offset,
        count,
        width,
        height,
        bits_per_sample,
        sample_format);
}

SP_LOWLEVEL_API int sp_tiff_write_raw_page_from_samples(
    const char *path,
    const uint8_t *buffer,
    size_t buffer_offset,
    size_t count,
    size_t capacity,
    uint32_t width,
    uint32_t height,
    uint16_t bits_per_sample,
    uint16_t sample_format,
    uint16_t samples_per_pixel) {

    if (buffer_offset > capacity || capacity - buffer_offset < count) {
        return SP_TIFF_BUFFER_TOO_SMALL;
    }

    return write_raw_page_with_samples(
        path,
        buffer + buffer_offset,
        count,
        width,
        height,
        bits_per_sample,
        sample_format,
        samples_per_pixel);
}

SP_LOWLEVEL_API int sp_tiff_write_encoded_page_from_samples(
    const char *path,
    const uint8_t *buffer,
    size_t buffer_offset,
    size_t count,
    size_t capacity,
    uint32_t width,
    uint32_t height,
    uint16_t bits_per_sample,
    uint16_t sample_format,
    uint16_t samples_per_pixel,
    uint16_t compression) {

    if (buffer_offset > capacity || capacity - buffer_offset < count) {
        return SP_TIFF_BUFFER_TOO_SMALL;
    }

    return write_encoded_page_with_samples(
        path,
        buffer + buffer_offset,
        count,
        width,
        height,
        bits_per_sample,
        sample_format,
        samples_per_pixel,
        compression,
        0);
}

SP_LOWLEVEL_API int sp_tiff_write_encoded_page_from_samples_opposite_endian(
    const char *path,
    const uint8_t *buffer,
    size_t buffer_offset,
    size_t count,
    size_t capacity,
    uint32_t width,
    uint32_t height,
    uint16_t bits_per_sample,
    uint16_t sample_format,
    uint16_t samples_per_pixel,
    uint16_t compression) {

    if (buffer_offset > capacity || capacity - buffer_offset < count) {
        return SP_TIFF_BUFFER_TOO_SMALL;
    }

    return write_encoded_page_with_samples(
        path,
        buffer + buffer_offset,
        count,
        width,
        height,
        bits_per_sample,
        sample_format,
        samples_per_pixel,
        compression,
        1);
}

SP_LOWLEVEL_API int sp_fftwf_complex_xy_inplace(
    float* interleaved,
    int width,
    int height,
    int inverse)
{
    return fftwf_complex_xy_inplace(interleaved, width, height, inverse);
}

SP_LOWLEVEL_API int sp_inv_fftwf_complex_xy_inplace(
    float* interleaved,
    int width,
    int height)
{
    return fftwf_complex_xy_inplace(interleaved, width, height, 1);
}

SP_LOWLEVEL_API int sp_fftwf_real_xy_to_complex(
    float* real,
    float* interleaved,
    int width,
    int height)
{
    return fftwf_real_xy_to_complex(real, interleaved, width, height);
}

SP_LOWLEVEL_API void* sp_fftwf_real_xy_plan_create(
    float* real,
    float* interleaved,
    int width,
    int height)
{
    return fftwf_real_xy_plan_create(real, interleaved, width, height);
}

SP_LOWLEVEL_API int sp_fftwf_real_xy_plan_execute(
    void* plan,
    float* real,
    float* interleaved)
{
    return fftwf_real_xy_plan_execute(static_cast<FftwfRealXYPlan*>(plan), real, interleaved);
}

SP_LOWLEVEL_API void sp_fftwf_real_xy_plan_destroy(
    void* plan)
{
    fftwf_real_xy_plan_destroy(static_cast<FftwfRealXYPlan*>(plan));
}

SP_LOWLEVEL_API void* sp_fftwf_complex_xy_to_real_plan_create(
    float* interleaved,
    float* real,
    int width,
    int height)
{
    return fftwf_complex_xy_to_real_plan_create(interleaved, real, width, height);
}

SP_LOWLEVEL_API int sp_fftwf_complex_xy_to_real_plan_execute(
    void* plan,
    float* interleaved,
    float* real)
{
    return fftwf_complex_xy_to_real_plan_execute(static_cast<FftwfComplexXYToRealPlan*>(plan), interleaved, real);
}

SP_LOWLEVEL_API void sp_fftwf_complex_xy_to_real_plan_destroy(
    void* plan)
{
    fftwf_complex_xy_to_real_plan_destroy(static_cast<FftwfComplexXYToRealPlan*>(plan));
}

SP_LOWLEVEL_API void* sp_fftwf_complex_xy_plan_create(
    float* interleaved,
    int width,
    int height,
    int inverse)
{
    return fftwf_complex_xy_plan_create(interleaved, width, height, inverse);
}

SP_LOWLEVEL_API int sp_fftwf_complex_xy_plan_execute(
    void* plan,
    float* interleaved)
{
    return fftwf_complex_xy_plan_execute(static_cast<FftwfComplexXYPlan*>(plan), interleaved);
}

SP_LOWLEVEL_API void sp_fftwf_complex_xy_plan_destroy(
    void* plan)
{
    fftwf_complex_xy_plan_destroy(static_cast<FftwfComplexXYPlan*>(plan));
}

SP_LOWLEVEL_API int sp_fftwf_complex_z_inplace(
    float* interleaved,
    int width,
    int height,
    int depth,
    int inverse)
{
    return fftwf_complex_z_inplace(interleaved, width, height, depth, inverse);
}

SP_LOWLEVEL_API int sp_inv_fftwf_complex_z_inplace(
    float* interleaved,
    int width,
    int height,
    int depth)
{
    return fftwf_complex_z_inplace(interleaved, width, height, depth, 1);
}

SP_LOWLEVEL_API int sp_fftwf_real_z_to_complex(
    float* real,
    float* interleaved,
    int width,
    int height,
    int depth)
{
    return fftwf_real_z_to_complex(real, interleaved, width, height, depth);
}

SP_LOWLEVEL_API void* sp_fftwf_complex_z_plan_create(
    float* interleaved,
    int width,
    int height,
    int depth,
    int inverse)
{
    return fftwf_complex_z_plan_create(interleaved, width, height, depth, inverse);
}

SP_LOWLEVEL_API int sp_fftwf_complex_z_plan_execute(
    void* plan,
    float* interleaved)
{
    return fftwf_complex_z_plan_execute(static_cast<FftwfComplexZPlan*>(plan), interleaved);
}

SP_LOWLEVEL_API void sp_fftwf_complex_z_plan_destroy(
    void* plan)
{
    fftwf_complex_z_plan_destroy(static_cast<FftwfComplexZPlan*>(plan));
}

SP_LOWLEVEL_API int sp_fftwf_complex_3d_inplace(
    float* interleaved,
    int width,
    int height,
    int depth,
    int inverse)
{
    return fftwf_complex_3d_inplace(interleaved, width, height, depth, inverse);
}

SP_LOWLEVEL_API int sp_inv_fftwf_complex_3d_inplace(
    float* interleaved,
    int width,
    int height,
    int depth)
{
    return fftwf_complex_3d_inplace(interleaved, width, height, depth, 1);
}

SP_LOWLEVEL_API int sp_fftwf_real_3d_to_complex(
    float* real,
    float* interleaved,
    int width,
    int height,
    int depth)
{
    return fftwf_real_3d_to_complex(real, interleaved, width, height, depth);
}

}
