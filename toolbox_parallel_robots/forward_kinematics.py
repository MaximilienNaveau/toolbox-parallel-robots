"""
-*- coding: utf-8 -*-
Virgile BATTO & Ludovic DE MATTEIS - February 2024

This module provides tools to perform the forward kinematics of a closed-loop system.
"""

import numpy as np
import pinocchio as pin

try:
    import casadi
    from pinocchio import casadi as caspin

    _WITH_CASADI = True
except ImportError:
    _WITH_CASADI = False

try:
    from proxsuite import proxqp as _proxqp

    _WITH_PROXQP = True
except ImportError:
    _WITH_PROXQP = False
from numpy.linalg import norm
from scipy.optimize import fmin_slsqp

from .actuation import qfree, mergeq, mergev
from .constraints import constraintsResidual


def _constraint_dim(cm):
    """
    Guard: IPOPT requires n_vars >= n_eq_constraints; if over-determined
    (e.g. redundant but consistent closed-loop constraints), fall back to Scipy.
    """
    return 6 if cm.shortname() == "FrameAnchorConstraintModel" else 3


def closedLoopForwardKinematicsCasadi(
    rmodel, rdata, cmodels, cdatas, actuation_model, q_mot_target=None, q_prec=None
):
    """
    Solves the closed-loop forward kinematics problem using Casadi + IpOpt.

    Args:
        rmodel (pinocchio.Model): Pinocchio robot model.
        rdata (pinocchio.Data): Pinocchio robot data.
        cmodels (list): Pinocchio constraint models list.
        cdatas (list): Pinocchio constraint datas list.
        actuation_model: Actuation model.
        q_mot_target (Optional): Target position of the motors axis of the robot (following the actuation model). Defaults to None.
        q_prec (Optional): Previous configuration of the free joints. Defaults to None (set to neutral model pose).

    Returns:
        q (numpy.ndarray): Configuration vector satisfying constraints (if optimization process succeeded).

    Notes:
        This function solves a minimization problem over q, where q is defined as q0 + dq. This removes the need for quaternion constraints and reduces the number of decision variables.

        The problem is formulated as follows:

        min || q - q_prec ||^2

        subject to:
            f_c(q) = 0              # Kinematics constraints are satisfied
            vq[motors] = q_motors   # The motors joints should be as commanded

        - f_c(q) represents the kinematics constraints.
        - vq[motors] represents the desired positions of the motors joints.
    """
    n_eq = sum(_constraint_dim(cm) for cm in cmodels)
    n_free = len(actuation_model.free_ids_v)
    if n_eq > n_free:
        raise ValueError(
            f"Too many constraints ({n_eq}) for the number of free variables ({n_free}). "
            "Consider using the Scipy SLSQP solver instead."
        )

    # * Defining casadi models
    casmodel = caspin.Model(rmodel)
    casdata = casmodel.createData()

    # * Getting ids of actuated and free joints
    mot_ids_q = actuation_model.mot_ids_q
    if q_prec is None or q_prec == []:
        q_prec = pin.neutral(rmodel)
    if q_mot_target is None:
        q_mot_target = np.zeros(len(mot_ids_q))

    # * Optimisation functions
    def constraints(q):
        Lc = constraintsResidual(
            casmodel,
            casdata,
            cmodels,
            cdatas,
            q,
            recompute=True,
            pinspace=caspin,
            quaternions=False,
        )
        return Lc

    cq = casadi.SX.sym("q", rmodel.nq, 1)
    cv = casadi.SX.sym("v", rmodel.nv, 1)
    constraints_cost = casadi.Function("constraint", [cq], [constraints(cq)])
    integrate = casadi.Function(
        "integrate", [cq, cv], [caspin.integrate(casmodel, cq, cv)]
    )

    # * Optimisation problem
    optim = casadi.Opti()
    vdqf = optim.variable(len(actuation_model.free_ids_v))
    vdq = mergev(casmodel, actuation_model, q_mot_target, vdqf)
    vq = integrate(q_prec, vdq)

    # * Constraints
    optim.subject_to(constraints_cost(vq) == 0)
    optim.subject_to(
        optim.bounded(rmodel.lowerPositionLimit, vq, rmodel.upperPositionLimit)
    )

    # * cost minimization
    total_cost = casadi.sumsqr(vdqf)
    optim.minimize(total_cost)

    opts = {}
    optim.solver("ipopt", opts)
    optim.set_initial(vdqf, np.zeros(len(actuation_model.free_ids_v)))
    try:
        optim.solve_limited()
        print("Solution found")
        q = optim.value(vq)
    except AttributeError:
        # ? Should we raise an error here? Or just return the previous configuration?
        print("ERROR in convergence, press enter to plot debug info.")
        input()
        q = optim.debug.value(vq)
        print(q)
    except Exception as e:
        print("Solve failed:", e)
        print("vdqf debug:", optim.debug.value(vdqf))
        print("vq debug:", optim.debug.value(vq))
        cv = optim.debug.value(vq)
        print("constraints at debug:", constraints_cost(cv))
        raise

    return q  # I always return a value even if convergence failed


def closedLoopForwardKinematicsScipy(
    rmodel, rdata, cmodels, cdatas, actuation_model, q_mot_target=None, q_prec=None
):
    """
    Solves the closed-loop forward kinematics problem using Scipy SLSQP.

        min || q_free - q_free_prec ||^2
        s.t. f_c(q) = 0,   q[motors] = q_mot_target

    Returns the best available configuration; does not fall back to other
    solvers.  For over-determined systems use closedLoopForwardKinematicsProxQP.
    """
    mot_ids_q = actuation_model.mot_ids_q
    if q_prec is None or (hasattr(q_prec, "__len__") and len(q_prec) == 0):
        q_prec = pin.neutral(rmodel)
    if q_mot_target is None:
        q_mot_target = np.zeros(len(mot_ids_q))
    q_free_prec = q_prec[actuation_model.free_ids_q]

    def costnorm(qF):
        return norm(qF - q_free_prec) ** 2

    def contraintesimp(qF):
        q = mergeq(rmodel, actuation_model, q_mot_target, qF)
        return constraintsResidual(
            rmodel, rdata, cmodels, cdatas, q,
            recompute=True, pinspace=pin, quaternions=True,
        )

    free_q_goal, _, _, imode, _ = fmin_slsqp(
        costnorm, q_free_prec, f_eqcons=contraintesimp,
        full_output=True, iprint=-1
    )
    return mergeq(rmodel, actuation_model, q_mot_target, free_q_goal)


def _proximal_with_fixed_motors(
    rmodel, rdata, cmodels, cdatas, actuation_model, q_mot_target, q_init,
    max_it=200, eps=1e-8
):
    """
    Newton projection satisfying all constraints while keeping motor joints
    fixed at q_mot_target.  Jacobian is computed via finite differences over
    free DOF only.

    Each linearised step solves the minimum-norm equality QP:
        min  1/2 ||dq||^2
        s.t. J_free @ dq = -c

    Solved with ProxQP (dense, warm-started) when available, otherwise falls
    back to numpy lstsq.  ProxQP is preferred because it maps directly to the
    C++ proxsuite::proxqp::dense::QP<double> solver for a future C++ port.
    """
    q = q_init.copy()
    free_ids_v = list(actuation_model.free_ids_v)
    n_free = len(free_ids_v)
    eps_fd = 1e-7

    def residual(q_):
        return constraintsResidual(rmodel, rdata, cmodels, cdatas, q_, recompute=True)

    # Determine constraint dimension from first evaluation
    c = residual(q)
    nc = len(c)

    # Cost: min 1/2 ||dq||^2  =>  H = I,  g = 0
    H = np.eye(n_free)
    g = np.zeros(n_free)

    if _WITH_PROXQP:
        # Initialise the solver once; dimensions (n_free, nc, 0) are constant.
        qp = _proxqp.dense.QP(n_free, nc, 0)
        qp.settings.eps_abs = 1e-9
        qp.settings.eps_rel = 0.0
        qp.settings.max_iter = 1000
        qp.settings.verbose = False
        # First solve uses a dedicated equality-constrained warm-start
        qp.settings.initial_guess = (
            _proxqp.InitialGuess.EQUALITY_CONSTRAINED_INITIAL_GUESS
        )
        _qp_initialized = False

    for _ in range(max_it):
        if np.linalg.norm(c, np.inf) < eps:
            break

        # Jacobian w.r.t. free DOF via forward finite differences
        J_free = np.zeros((nc, n_free))
        for i, fv in enumerate(free_ids_v):
            dq_fd = np.zeros(rmodel.nv)
            dq_fd[fv] = eps_fd
            J_free[:, i] = (
                residual(pin.integrate(rmodel, q, dq_fd)) - c) / eps_fd

        b = -c  # equality RHS: J_free @ dq = -c

        if _WITH_PROXQP:
            if not _qp_initialized:
                qp.init(
                    H,
                    g,
                    J_free.astype(np.float64),
                    b.astype(np.float64),
                    None, None, None,
                )
                _qp_initialized = True
            else:
                # Warm-start: reuse previous primal/dual from last Newton step
                qp.settings.initial_guess = (
                    _proxqp.InitialGuess.WARM_START_WITH_PREVIOUS_RESULT
                )
                qp.update(A=J_free.astype(np.float64), b=b.astype(np.float64))
            qp.solve()
            dqfree = qp.results.x
        else:
            dqfree, _, _, _ = np.linalg.lstsq(J_free, b, rcond=None)

        dq = np.zeros(rmodel.nv)
        for i, fv in enumerate(free_ids_v):
            dq[fv] = dqfree[i]

        q = pin.integrate(rmodel, q, dq)
        c = residual(q)  # reuse for convergence check at top of next iteration

    # Re-enforce exact motor values
    for qi, mid in zip(q_mot_target, actuation_model.mot_ids_q):
        q[mid] = qi
    return q


def closedLoopForwardKinematicsProxQP(
    rmodel, rdata, cmodels, cdatas, actuation_model, q_mot_target=None, q_prec=None
):
    """
    Solves the closed-loop forward kinematics using a Newton SQP loop.
    Each linearised step solves the minimum-norm equality QP:

        min  1/2 ||dq_free||^2
        s.t. J_free @ dq_free = -c

    The Jacobian is computed by finite differences over the free DOF only.
    Handles over-determined systems (n_constraints > n_free_dof) via lstsq
    when ProxQP is unavailable.

    Uses ProxQP (dense, warm-started across Newton steps) when available;
    the structure mirrors proxsuite::proxqp::dense::QP<double> for a direct
    C++ port.
    """
    mot_ids_q = actuation_model.mot_ids_q
    if q_prec is None or (hasattr(q_prec, "__len__") and len(q_prec) == 0):
        q_prec = pin.neutral(rmodel)
    if q_mot_target is None:
        q_mot_target = np.zeros(len(mot_ids_q))

    q_init = mergeq(
        rmodel, actuation_model, q_mot_target,
        q_prec[actuation_model.free_ids_q]
    )
    return _proximal_with_fixed_motors(
        rmodel, rdata, cmodels, cdatas, actuation_model, q_mot_target, q_init
    )


def closedLoopForwardKinematicsCholesky(
        rmodel, rdata, cmodels, cdatas, actuation_model,
        q_mot_target, q_prec=None):
    # ── Inverse geometry: satisfy constraints at the initial configuration ───
    rho = 1e-10
    mu = 1e-4

    q_free = qfree(actuation_model,
                   q_prec if q_prec is not None else pin.neutral(rmodel))
    q = mergeq(rmodel, actuation_model, q_mot_target, q_free)
    constraint_size = sum(cm.residualSize() for cm in cmodels)
    y = np.ones(constraint_size)
    cvalues = np.zeros(constraint_size)
    rdata.M = np.eye(rmodel.nv) * rho
    kkt_constraint = pin.ContactCholeskyDecomposition(
        rmodel, rdata, cmodels, cdatas
    )
    eps = 1e-10
    N = 100
    for k in range(N):
        pin.computeJointJacobians(rmodel, rdata, q)
        rdata.q_in = q
        for cm, cd in zip(cmodels, cdatas):
            cm.calc(rmodel, rdata, cd)
        kkt_constraint.compute(
            rmodel, rdata, cmodels, cdatas, mu)

        primal_feas = 0.0
        dual_feas = 0.0
        cindex = 0
        cdim = 0
        for i, (cm, cd) in enumerate(zip(cmodels, cdatas)):
            constraint_value = cd.c1Mc2.translation
            J = pin.getFrameJacobian(
                rmodel,
                rdata,
                cm.joint1_id,
                cm.joint1_placement,
                cm.reference_frame,
            )[:3, :]
            primal_feas += np.linalg.norm(constraint_value, np.inf)
            dual_feas += np.linalg.norm(J.T.dot(constraint_value + y), np.inf)
            cdim = cm.residualSize()
            cvalues[cindex:cindex + cdim] = constraint_value
            cindex += cdim

        if primal_feas < eps and dual_feas < eps:
            print("Inverse geometry converged at iteration", k)
            break
        rhs = np.concatenate(
            [-cvalues - y * mu, np.zeros(rmodel.nv)])
        dz = kkt_constraint.solve(rhs)
        dy = dz[:constraint_size]
        dq = dz[constraint_size:]

        # Keep motor joints fixed at q_mot_target
        for mot_v_id in actuation_model.mot_ids_v:
            dq[mot_v_id] = 0.0

        alpha = 1.0
        q = pin.integrate(rmodel, q, -alpha * dq)
        y -= alpha * (-dy + y)

    q_sol = (q[:] + np.pi) % (2 * np.pi) - np.pi
    print("Initial configuration:", q_sol.T)
    return q_sol


def closedLoopForwardKinematics(*args, **kwargs):
    """
    Dispatcher: selects the best available closed-loop FK solver.

    Priority: ProxQP (handles over-determined) > CasADi+IPOPT > Scipy SLSQP.
    """
    if _WITH_PROXQP:
        return closedLoopForwardKinematicsProxQP(*args, **kwargs)
    elif _WITH_CASADI:
        return closedLoopForwardKinematicsCasadi(*args, **kwargs)
    else:
        return closedLoopForwardKinematicsScipy(*args, **kwargs)
