import numpy as np
from numba import njit

U, R, F, D, L, B = 0, 1, 2, 3, 4, 5

@njit(cache=True, inline='always')
def rotate_face_clockwise(face):
    return np.rot90(face, -1)

@njit(cache=True, inline='always')
def rotate_face_counter_clockwise(face):
    return np.rot90(face, 1)

@njit(cache=True, inline='always')
def rotate_face_180(face):
    return np.rot90(face, 2)

@njit(cache=True, inline='always')
def deep_copy_cube(cube):
    return np.copy(cube)

# ══════════════════════════════════════════════════════════════
# WHOLE-CUBE ROTATIONS (FIXED)
# ══════════════════════════════════════════════════════════════

@njit(cache=True)
def whole_x_cw(cube):
    """Trục X CW (như R): F→U, D→F, B(180)→D, U(180)→B"""
    c = deep_copy_cube(cube)
    c[U] = cube[F].copy()
    c[F] = cube[D].copy()
    c[D] = rotate_face_180(cube[B])
    c[B] = rotate_face_180(cube[U])
    c[R] = rotate_face_clockwise(cube[R])
    c[L] = rotate_face_counter_clockwise(cube[L])
    return c

@njit(cache=True)
def whole_x_ccw(cube):
    """Trục X CCW: B(180)→U, U→F, D(180)→B, F→D"""
    c = deep_copy_cube(cube)
    c[U] = rotate_face_180(cube[B])
    c[F] = cube[U].copy()
    c[D] = cube[F].copy()
    c[B] = rotate_face_180(cube[D])
    c[R] = rotate_face_counter_clockwise(cube[R])
    c[L] = rotate_face_clockwise(cube[L])
    return c

@njit(cache=True)
def whole_x2(cube):
    """Trục X 180: U↔D(180), F↔B(180)"""
    c = deep_copy_cube(cube)
    c[U] = rotate_face_180(cube[D])
    c[D] = rotate_face_180(cube[U])
    c[F] = rotate_face_180(cube[B])
    c[B] = rotate_face_180(cube[F])
    c[R] = rotate_face_180(cube[R])
    c[L] = rotate_face_180(cube[L])
    return c

@njit(cache=True)
def whole_y_cw(cube):
    """Trục Y CW: R→F, F→L, L→B, B→R"""
    c = deep_copy_cube(cube)
    c[F] = cube[R].copy()
    c[L] = cube[F].copy()
    c[B] = cube[L].copy()
    c[R] = cube[B].copy()
    c[U] = rotate_face_clockwise(cube[U])
    c[D] = rotate_face_counter_clockwise(cube[D])
    return c

@njit(cache=True)
def whole_y_ccw(cube):
    """Trục Y CCW: L→F, F→R, R→B, B→L"""
    c = deep_copy_cube(cube)
    c[F] = cube[L].copy()
    c[R] = cube[F].copy()
    c[B] = cube[R].copy()
    c[L] = cube[B].copy()
    c[U] = rotate_face_counter_clockwise(cube[U])
    c[D] = rotate_face_clockwise(cube[D])
    return c

@njit(cache=True)
def whole_y2(cube):
    """Trục Y 180: F↔B, R↔L"""
    c = deep_copy_cube(cube)
    c[F] = cube[B].copy()
    c[B] = cube[F].copy()
    c[R] = cube[L].copy()
    c[L] = cube[R].copy()
    c[U] = rotate_face_180(cube[U])
    c[D] = rotate_face_180(cube[D])
    return c

@njit(cache=True)
def whole_z_cw(cube):
    """
    ⭐ FIXED: Trục Z CW (như F): L→U→R→D→L
    TẤT CẢ mặt chu vi xoay CLOCKWISE
    """
    c = deep_copy_cube(cube)
    c[U] = rotate_face_clockwise(cube[L])
    c[R] = rotate_face_clockwise(cube[U])
    c[D] = rotate_face_clockwise(cube[R])
    c[L] = rotate_face_clockwise(cube[D])
    c[F] = rotate_face_clockwise(cube[F])
    c[B] = rotate_face_counter_clockwise(cube[B])
    return c

@njit(cache=True)
def whole_z_ccw(cube):
    """
    ⭐ FIXED: Trục Z CCW: R→U→L→D→R
    TẤT CẢ mặt chu vi xoay COUNTER_CLOCKWISE
    """
    c = deep_copy_cube(cube)
    c[U] = rotate_face_counter_clockwise(cube[R])
    c[L] = rotate_face_counter_clockwise(cube[U])
    c[D] = rotate_face_counter_clockwise(cube[L])
    c[R] = rotate_face_counter_clockwise(cube[D])
    c[F] = rotate_face_counter_clockwise(cube[F])
    c[B] = rotate_face_clockwise(cube[B])
    return c

@njit(cache=True)
def normalize_dlb(cube):
    """
    Normalize cube về orientation chuẩn:
    D[1,0] = 3, L[1,0] = 4, B[1,1] = 5
    """
    for face_up in range(6):
        if   face_up == 0: base = deep_copy_cube(cube)
        elif face_up == 1: base = whole_z_ccw(cube)
        elif face_up == 2: base = whole_x_cw(cube)
        elif face_up == 3: base = whole_x2(cube)
        elif face_up == 4: base = whole_z_cw(cube)
        else:              base = whole_x_ccw(cube)

        for yr in range(4):
            if   yr == 0: c = deep_copy_cube(base)
            elif yr == 1: c = whole_y_cw(base)
            elif yr == 2: c = whole_y2(base)
            else:         c = whole_y_ccw(base)

            if (c[D, 1, 0] == np.int8(3) and
                c[L, 1, 0] == np.int8(4) and
                c[B, 1, 1] == np.int8(5)):
                return c

    return cube
