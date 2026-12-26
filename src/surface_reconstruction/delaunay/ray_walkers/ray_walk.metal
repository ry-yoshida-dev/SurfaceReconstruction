// One thread per segment: walks through the tetrahedralization facet by
// facet, as MetalRayWalker documents.
#include <metal_stdlib>
using namespace metal;

// The facet the segment v + s d, s in [0, 1], leaves tetrahedron t through,
// and the s, at least zero, at which it crosses; -1 when it heads out of no
// facet. A facet through the vertex is crossed at s = 0 exactly; of facets
// crossed at the same s, the one the segment leaves most steeply is taken.
static inline int leaving_facet(
    device const float* planes,
    device const int* tetrahedra,
    int t,
    int start_vertex,
    float3 o,
    float3 d,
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
        const float speed = dot(normal, d);
        if (speed > 0.0f) {
            const bool is_through = is_around && tetrahedra[t * 4 + k] != start_vertex;
            const float s =
                is_through ? 0.0f : max((plane[3] - dot(normal, o)) / speed, 0.0f);
            if (s < crossing || (s == crossing && speed > steepest)) {
                crossing = s;
                steepest = speed;
                facet = k;
            }
        }
    }
    return facet;
}

kernel void free_space(
    device const float* points [[buffer(0)]],      // (N, 3)
    device const int* tetrahedra [[buffer(1)]],    // (T, 4)
    device const float* planes [[buffer(2)]],      // (T, 4, 4)
    device const int* neighbors [[buffer(3)]],     // (T, 4)
    device const int* vertices [[buffer(4)]],      // (R,)
    device const int* starts [[buffer(5)]],        // (R,)
    device const float* directions [[buffer(6)]],  // (R, 3)
    device const float* weights [[buffer(7)]],     // (R,)
    device const float* sigmas [[buffer(8)]],      // (R,)
    device atomic_float* incoming [[buffer(9)]],   // (T, 4)
    device atomic_float* cameras [[buffer(10)]],   // (T,)
    device atomic_float* beyond [[buffer(11)]],    // (T, 4)
    constant long& count [[buffer(12)]],
    constant long& max_steps [[buffer(13)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= (uint)count) {
        return;
    }
    const int start_vertex = vertices[index];
    const float3 o = float3(points[3 * start_vertex], points[3 * start_vertex + 1], points[3 * start_vertex + 2]);
    const float3 d = float3(
        directions[3 * index], directions[3 * index + 1], directions[3 * index + 2]);
    const float length_ = length(d);
    const float weight = weights[index];
    const float sigma = sigmas[index];
    int t = starts[index];
    for (long step = 0; step < max_steps; ++step) {
        float crossing;
        const int facet = leaving_facet(planes, tetrahedra, t, start_vertex, o, d, crossing);
        if (facet < 0 || crossing >= 1.0f) {
            atomic_fetch_add_explicit(&cameras[t], weight, memory_order_relaxed);
            return;
        }
        const float along = crossing * length_ / sigma;
        const float crossing_weight = weight * (1.0f - exp(-0.5f * along * along));
        atomic_fetch_add_explicit(&incoming[t * 4 + facet], crossing_weight, memory_order_relaxed);
        const int neighbor = neighbors[t * 4 + facet];
        if (neighbor < 0) {
            atomic_fetch_add_explicit(&beyond[t * 4 + facet], weight, memory_order_relaxed);
            return;
        }
        t = neighbor;
    }
}

kernel void end_cells(
    device const float* points [[buffer(0)]],      // (N, 3)
    device const int* tetrahedra [[buffer(1)]],    // (T, 4)
    device const float* planes [[buffer(2)]],      // (T, 4, 4)
    device const int* neighbors [[buffer(3)]],     // (T, 4)
    device const int* vertices [[buffer(4)]],      // (R,)
    device const int* starts [[buffer(5)]],        // (R,)
    device const float* directions [[buffer(6)]],  // (R, 3)
    device int* last [[buffer(7)]],                // (R,)
    device int* exits [[buffer(8)]],               // (R,)
    constant long& count [[buffer(9)]],
    constant long& max_steps [[buffer(10)]],
    uint index [[thread_position_in_grid]])
{
    if (index >= (uint)count) {
        return;
    }
    const int start_vertex = vertices[index];
    const float3 o = float3(points[3 * start_vertex], points[3 * start_vertex + 1], points[3 * start_vertex + 2]);
    const float3 d = float3(
        directions[3 * index], directions[3 * index + 1], directions[3 * index + 2]);
    int t = starts[index];
    int exit_facet = -1;
    for (long step = 0; step < max_steps; ++step) {
        float crossing;
        const int facet = leaving_facet(planes, tetrahedra, t, start_vertex, o, d, crossing);
        if (facet < 0 || crossing >= 1.0f) {
            break;
        }
        const int neighbor = neighbors[t * 4 + facet];
        if (neighbor < 0) {
            exit_facet = facet;
            break;
        }
        t = neighbor;
    }
    last[index] = t;
    exits[index] = exit_facet;
}
