// One thread per unknown node: the stiffness matrix times the coefficients,
// as MetalLaplacianKernel documents.
#include <metal_stdlib>
using namespace metal;

kernel void laplacian(
    device const float* halo [[buffer(0)]],       // (B, 12, 12, 12)
    device const uint* centers [[buffer(1)]],     // (N,), halo index of each node
    device const float* mass [[buffer(2)]],       // (3, N, 5)
    device const float* stiffness [[buffer(3)]],  // (3, N, 5)
    device float* result [[buffer(4)]],           // (N,)
    constant long& count [[buffer(5)]],
    uint index [[thread_position_in_grid]])
{
    const uint nodes = (uint)count;
    if (index >= nodes) {
        return;
    }
    float mx[5], my[5], mz[5], dx[5], dy[5], dz[5];
    for (uint k = 0; k < 5; ++k) {
        mx[k] = mass[index * 5 + k];
        my[k] = mass[(nodes + index) * 5 + k];
        mz[k] = mass[(2 * nodes + index) * 5 + k];
        dx[k] = stiffness[index * 5 + k];
        dy[k] = stiffness[(nodes + index) * 5 + k];
        dz[k] = stiffness[(2 * nodes + index) * 5 + k];
    }
    // The first neighbor is two nodes back along each axis of the 12^3 halo.
    const uint first = centers[index] - (2 * 144 + 2 * 12 + 2);
    float total = 0.0f;
    for (uint i = 0; i < 5; ++i) {
        for (uint j = 0; j < 5; ++j) {
            device const float* row = halo + first + i * 144 + j * 12;
            float along_mass = 0.0f;
            float along_stiffness = 0.0f;
            for (uint k = 0; k < 5; ++k) {
                along_mass += row[k] * mz[k];
                along_stiffness += row[k] * dz[k];
            }
            total += (dx[i] * my[j] + mx[i] * dy[j]) * along_mass
                + mx[i] * my[j] * along_stiffness;
        }
    }
    result[index] = total;
}
