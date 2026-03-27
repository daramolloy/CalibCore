/**
 * @file calib_render.h
 * @brief Plain C API for projecting / unprojecting points through any registered
 *        camera model.  Intended for use from Python via ctypes — no pybind11
 *        or other Python-specific dependency required.
 *
 * All functions are thread-safe (stateless except for the static error buffer,
 * which is protected by a mutex).
 */
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Project @p n_pts 3D points in the camera frame to pixel coordinates.
 *
 * @param model_id       Registered camera model id (e.g. "brown_conrady").
 * @param fx fy cx cy skew  Pinhole intrinsics.
 * @param fwd_coeffs     Forward distortion coefficients (may be NULL / n_fwd=0).
 * @param n_fwd          Length of fwd_coeffs.
 * @param bwd_coeffs     Backward undistortion coefficients (may be NULL / n_bwd=0).
 * @param n_bwd          Length of bwd_coeffs.
 * @param pts_xyz        Flat array [x0,y0,z0, x1,y1,z1, …], length 3*n_pts.
 * @param n_pts          Number of points.
 * @param out_uv         Caller-allocated output [u0,v0, u1,v1, …], length 2*n_pts.
 *                       Points that project behind the camera receive NaN.
 * @return 0 on success, -1 if the model_id is unknown.
 */
int calib_project(const char *model_id, double fx, double fy, double cx, double cy, double skew,
                  const double *fwd_coeffs, int n_fwd, const double *bwd_coeffs, int n_bwd,
                  const double *pts_xyz, int n_pts, double *out_uv);

/**
 * Unproject @p n_pts distorted pixel coordinates to unit direction vectors in
 * the camera frame.  The returned vectors point "into the scene" (z > 0 for
 * forward-facing points).
 *
 * @param out_xyz  Caller-allocated [x0,y0,z0, …], length 3*n_pts (unit length).
 * @return 0 on success, -1 if model_id is unknown.
 */
int calib_unproject(const char *model_id, double fx, double fy, double cx, double cy, double skew,
                    const double *fwd_coeffs, int n_fwd, const double *bwd_coeffs, int n_bwd,
                    const double *pixels_uv, int n_pts, double *out_xyz);

/**
 * Return a null-terminated array of registered model id strings.
 * The array and its strings are statically allocated — do not free them.
 */
const char *const *calib_list_models(void);

/** Human-readable description of the last error on the calling thread. */
const char *calib_last_error(void);

#ifdef __cplusplus
}
#endif
