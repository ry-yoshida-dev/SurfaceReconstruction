// One thread per segment: walks through the tetrahedralization facet by
// facet, as RayWalker documents.
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)

// Sums of products in the order of the tensor walker, without fused operations.
static inline float ordered_dot(float3 a, float3 b)
{
    return (a.x * b.x + a.y * b.y) + a.z * b.z;
}

// The facet, other than the entry facet, that the segment v + s d leaves
// tetrahedron t through, and the s, at least the current one, at which it
// crosses; -1 when it heads out of no facet. A facet through the vertex is
// crossed at the current s exactly; of facets crossed at the same s, the one
// the segment leaves most steeply is taken.
static inline int leaving_facet(
    device const float* planes,
    device const int* tetrahedra,
    int t,
    int entry,
    int start_vertex,
    float3 o,
    float3 d,
    float current,
    thread float& crossing)
{
    bool is_around = false;
    for (int k = 0; k < 4; ++k) {
        is_around = is_around || tetrahedra[t * 4 + k] == start_vertex;
    }
    int facet = -1;
    float steepest = 0.0f;
    crossing = INFINITY;
    for (int k = 0; k < 4; ++k) {
        device const float* plane = planes + (t * 4 + k) * 4;
        const float3 normal = float3(plane[0], plane[1], plane[2]);
        const float speed = ordered_dot(normal, d);
        if (k != entry && speed > 0.0f) {
            const bool is_through = is_around && tetrahedra[t * 4 + k] != start_vertex;
            const float s = is_through
                ? current
                : max(precise::divide(plane[3] - ordered_dot(normal, o), speed), current);
            if (s < crossing || (s == crossing && speed > steepest)) {
                crossing = s;
                steepest = speed;
                facet = k;
            }
        }
    }
    return facet;
}

static inline float3 vertex_position(device const float* points, int start_vertex)
{
    return float3(
        points[3 * start_vertex], points[3 * start_vertex + 1], points[3 * start_vertex + 2]);
}

kernel void free_space(
    device const float* points [[buffer(0)]],      // (N, 3)
    device const int* tetrahedra [[buffer(1)]],    // (T, 4)
    device const float* planes [[buffer(2)]],      // (T, 4, 4)
    device const int* neighbors [[buffer(3)]],     // (T, 4)
    device const int* mirrors [[buffer(4)]],       // (T, 4)
    device const int* vertices [[buffer(5)]],      // (R,)
    device const int* starts [[buffer(6)]],        // (R,)
    device const float* directions [[buffer(7)]],  // (R, 3)
    device const float* weights [[buffer(8)]],     // (R,)
    device const float* sigmas [[buffer(9)]],      // (R,)
    device atomic_float* incoming [[buffer(10)]],  // (T, 4)
    device atomic_float* cameras [[buffer(11)]],   // (T,)
    device atomic_float* beyond [[buffer(12)]],    // (T, 4)
    constant long& count [[buffer(13)]],
    constant long& max_steps [[buffer(14)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= (uint)count) {
        return;
    }
    const int start_vertex = vertices[index];
    const float3 o = vertex_position(points, start_vertex);
    const float3 d = float3(
        directions[3 * index], directions[3 * index + 1], directions[3 * index + 2]);
    const float length_ = length(d);
    const float weight = weights[index];
    const float sigma = sigmas[index];
    int t = starts[index];
    int entry = -1;
    float current = 0.0f;
    for (long step = 0; step < max_steps; ++step) {
        float crossing;
        const int facet = leaving_facet(
            planes, tetrahedra, t, entry, start_vertex, o, d, current, crossing);
        if (facet < 0 || crossing >= 1.0f) {
            atomic_fetch_add_explicit(&cameras[t], weight, memory_order_relaxed);
            return;
        }
        const float along = crossing * length_ / sigma;
        const float crossing_weight = weight * (1.0f - exp(-0.5f * along * along));
        atomic_fetch_add_explicit(
            &incoming[t * 4 + facet], crossing_weight, memory_order_relaxed);
        const int neighbor = neighbors[t * 4 + facet];
        if (neighbor < 0) {
            atomic_fetch_add_explicit(&beyond[t * 4 + facet], weight, memory_order_relaxed);
            return;
        }
        entry = mirrors[t * 4 + facet];
        current = crossing;
        t = neighbor;
    }
}

kernel void end_cells(
    device const float* points [[buffer(0)]],      // (N, 3)
    device const int* tetrahedra [[buffer(1)]],    // (T, 4)
    device const float* planes [[buffer(2)]],      // (T, 4, 4)
    device const int* neighbors [[buffer(3)]],     // (T, 4)
    device const int* mirrors [[buffer(4)]],       // (T, 4)
    device const int* vertices [[buffer(5)]],      // (R,)
    device const int* starts [[buffer(6)]],        // (R,)
    device const float* directions [[buffer(7)]],  // (R, 3)
    device int* last [[buffer(8)]],                // (R,)
    device int* exits [[buffer(9)]],               // (R,)
    constant long& count [[buffer(10)]],
    constant long& max_steps [[buffer(11)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= (uint)count) {
        return;
    }
    const int start_vertex = vertices[index];
    const float3 o = vertex_position(points, start_vertex);
    const float3 d = float3(
        directions[3 * index], directions[3 * index + 1], directions[3 * index + 2]);
    int t = starts[index];
    int entry = -1;
    float current = 0.0f;
    // Unfinished until the segment ends.
    int exit_facet = -2;
    for (long step = 0; step < max_steps; ++step) {
        float crossing;
        const int facet = leaving_facet(
            planes, tetrahedra, t, entry, start_vertex, o, d, current, crossing);
        if (facet < 0 || crossing >= 1.0f) {
            exit_facet = -1;
            break;
        }
        const int neighbor = neighbors[t * 4 + facet];
        if (neighbor < 0) {
            exit_facet = facet;
            break;
        }
        entry = mirrors[t * 4 + facet];
        current = crossing;
        t = neighbor;
    }
    last[index] = t;
    exits[index] = exit_facet;
}
