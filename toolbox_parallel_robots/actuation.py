"""
-*- coding: utf-8 -*-
Virgile BATTO & Ludovic DE MATTEIS - February 2024

This module provides tools to merge and split configuration into actuated and non-actuated parts.
It also contains tools to freeze joints from a model.
"""

import casadi
import numpy as np
import pinocchio as pin


def qfree(actuation_model, q):
    """
    Return the non-actuated coordinates of q.

    Args:
        actuation_model (object): Robot actuation model.
        q (numpy.ndarray): Complete configuration vector.

    Returns:
        numpy.ndarray: Non-actuated part of q, ordered as it was in q.
    """
    mask = np.zeros_like(q, bool)
    mask[actuation_model.free_ids_q] = True
    return q[mask]


def qmot(actuation_model, q):
    """
    Return the actuated coordinates of q.

    Args:
        actuation_model (object): Robot actuation model.
        q (numpy.ndarray): Complete configuration vector.

    Returns:
        numpy.ndarray: Actuated part of q, ordered as it was in q.
    """
    mask = np.zeros_like(q, bool)
    mask[actuation_model.mot_ids_q] = True
    return q[mask]


def vmot(actuation_model, v):
    """
    Return the actuated coordinates of the articular velocity vector v.

    Args:
        actuation_model (object): Robot actuation model.
        v (numpy.ndarray): Complete articular velocity vector.

    Returns:
        numpy.ndarray: Actuated part of v, ordered as it was in v.
    """
    mask = np.zeros_like(v, bool)
    mask[actuation_model.mot_ids_v] = True
    return v[mask]


def vfree(actuation_model, v):
    """
    Return the non-actuated coordinates of the articular velocity vector v.

    Args:
        actuation_model (object): Robot actuation model.
        v (numpy.ndarray): Complete articular velocity vector.

    Returns:
        numpy.ndarray: Non-actuated part of v, ordered as it was in v.
    """
    mask = np.zeros_like(v, bool)
    mask[actuation_model.free_ids_v] = True
    return v[mask]


def _assign(target, idxs, value):
    """helper to write values into v at integer index or iterable of indices"""
    if hasattr(idxs, "__iter__") and not isinstance(idxs, (str, bytes)):
        # value may be scalar or vector-like
        for k, ii in enumerate(idxs):
            if hasattr(value, "shape") and getattr(value, "shape", None) is not None and len(value) > k:
                target[ii] = value[k]
            else:
                target[ii] = value
    else:
        target[idxs] = value


def _is_sx(x):
    """pick casadi matrix type consistent with inputs"""
    import casadi as ca
    return isinstance(x, ca.SX) or getattr(x, "__class__", None).__name__ == "SX"


def mergeq(model, actuation_model, q_mot, q_free):
    """
    Concatenate q_mot and q_free to make a configuration vector q that corresponds to the robot structure.
    This function includes Casadi support.

    Args:
        model (pinocchio.Model): Pinocchio robot model.
        actuation_model (object): Robot actuation model.
        q_mot (numpy.ndarray): The actuated part of q.
        q_free (numpy.ndarray): The non-actuated part of q.

    Returns:
        numpy.ndarray: The merged articular configuration vector.
    """
    if not isinstance(model, pin.casadi.Model):
        q = np.zeros(model.nq)
        for q_i, mot_ids_q in zip(q_mot, actuation_model.mot_ids_q):
            q[mot_ids_q] = q_i

        for q_i, free_ids_q in zip(q_free, actuation_model.free_ids_q):
            q[free_ids_q] = q_i
    else:
        import casadi as ca
        cas_type = ca.SX if _is_sx(q_mot) or _is_sx(q_free) else ca.MX
        q = cas_type.zeros(model.nq, 1)

        for qi, mot_ids_q in enumerate(actuation_model.mot_ids_q):
            _assign(q, mot_ids_q, q_mot[qi])
        for qi, free_ids_q in enumerate(actuation_model.free_ids_q):
            _assign(q, free_ids_q, q_free[qi])
    return q


def mergev(model, actuation_model, v_mot, v_free):
    """
    Concatenate v_mot and v_free to make a velocity vector v that corresponds to the robot structure.
    This function includes Casadi support.

    Args:
        model (pinocchio.Model): Pinocchio robot model.
        actuation_model (object): Robot actuation model.
        v_mot (numpy.ndarray): The actuated part of v.
        v_free (numpy.ndarray): The non-actuated part of v.

    Returns:
        numpy.ndarray: The merged articular velocity vector.
    """
    if not isinstance(model, pin.casadi.Model):
        v = np.zeros(model.nv)
        for v_i, mot_ids_v in zip(v_mot, actuation_model.mot_ids_v):
            v[mot_ids_v] = v_i

        for v_i, free_ids_v in zip(v_free, actuation_model.free_ids_v):
            v[free_ids_v] = v_i
    else:
        import casadi as ca
        cas_type = ca.SX if _is_sx(v_mot) or _is_sx(v_free) else ca.MX
        v = cas_type.zeros(model.nv, 1)

        for vi, mot_ids_v in enumerate(actuation_model.mot_ids_v):
            _assign(v, mot_ids_v, v_mot[vi])
        for vi, free_ids_v in enumerate(actuation_model.free_ids_v):
            _assign(v, free_ids_v, v_free[vi])
    return v
