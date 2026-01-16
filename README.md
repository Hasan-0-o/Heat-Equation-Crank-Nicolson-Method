# Heat-Equation-Crank-Nicolson-Method
2D Crank–Nicolson (Peaceman-Rachford ADI) solver for the heat equation:

    u_t = alpha * (u_xx + u_yy) + f(x,y,t),   on (0,Lx)x(0,Ly), 0<t<=T
    u(x,y,0) = u0(x,y)
    Dirichlet BCs on all four boundaries:
        u(0,y,t) = g_left(y,t)
        u(Lx,y,t) = g_right(y,t)
        u(x,0,t) = g_bottom(x,t)
        u(x,Ly,t) = g_top(x,t)
        
def _thomas_batch(a, b, c, d):
    """
    Thomas algorithm for many right-hand sides.
    Solves tridiagonal systems with lower diag a (len n-1),
    main diag b (len n), upper diag c (len n-1), and RHS d (shape (n,) or (n, m)).
    Returns solution x of shape d.shape.

    a, c: 1D arrays length n-1
    b: 1D array length n
    d: 1D array length n or 2D array (n, m)
    """
    n = b.size
    # ensure d is 2D (n, m)
    d_was_1d = False
    if d.ndim == 1:
        d = d.reshape(n, 1)
        d_was_1d = True
    m = d.shape[1]

    cp = np.empty(n - 1, dtype=float)
    dp = np.empty((n, m), dtype=float)

    # Forward sweep
    cp[0] = c[0] / b[0]
    dp[0, :] = d[0, :] / b[0]
    for i in range(1, n - 1):
        denom = b[i] - a[i - 1] * cp[i - 1]
        cp[i] = c[i] / denom
        dp[i, :] = (d[i, :] - a[i - 1] * dp[i - 1, :]) / denom
    # last row
    denom = b[n - 1] - a[n - 2] * cp[n - 2]
    dp[n - 1, :] = (d[n - 1, :] - a[n - 2] * dp[n - 2, :]) / denom

    # Back substitution
    x = np.empty_like(dp)
    x[n - 1, :] = dp[n - 1, :]
    for i in range(n - 2, -1, -1):
        x[i, :] = dp[i, :] - cp[i] * x[i + 1, :]

    if d_was_1d:
        return x[:, 0]
    return x


def crank_nicolson_2d(
    alpha,
    Lx,
    Ly,
    Nx,
    Ny,
    dt,
    tmax,
    u0_func,
    bc_left_func,
    bc_right_func,
    bc_bottom_func,
    bc_top_func,
    source_func=None,
    save_all=False,
):
    """
    Peaceman-Rachford ADI Crank-Nicolson solver for 2D heat equation.

    Parameters
    ----------
    alpha : float
        Diffusion coefficient.
    Lx, Ly : floats
        Domain lengths in x and y directions.
    Nx, Ny : ints
        Number of grid points in x and y including boundaries (>=3).
    dt : float
        Time-step size.
    tmax : float
        Final time.
    u0_func : callable
        initial condition u0_func(X, Y) -> array shape (Ny, Nx) or broadcastable.
    bc_left_func(y, t) -> array length Ny or scalar
    bc_right_func(y, t)
    bc_bottom_func(x, t)
    bc_top_func(x, t)
        Boundary condition functions (Dirichlet). They should accept
        a 1D array of coordinates and time t and return same-shaped array.
    source_func(x_grid, y_grid, t) or source_func(x_interior, y_interior, t)
        Optional source f(x,y,t). Should accept meshgrid arrays or coordinate arrays.
        If None, f=0.
    save_all : bool
        If True return full time history array of shape (Nt+1, Ny, Nx).
        Else return only final state (Ny, Nx).

    Returns
    -------
    x : 1D array length Nx
    y : 1D array length Ny
    tvec : 1D array length Nt+1
    U : if save_all: ndarray (Nt+1, Ny, Nx) else ndarray (Ny, Nx)
    """
    if Nx < 3 or Ny < 3:
        raise ValueError("Nx and Ny must be at least 3 (include boundaries).")

    x = np.linspace(0.0, Lx, Nx)
    y = np.linspace(0.0, Ly, Ny)
    dx = x[1] - x[0]
    dy = y[1] - y[0]

    Nt = int(np.ceil(tmax / dt))
    tvec = np.linspace(0.0, Nt * dt, Nt + 1)

    # interior sizes
    nx_in = Nx - 2
    ny_in = Ny - 2

    # ADI parameters
    rx = alpha * dt / (2.0 * dx * dx)  # note factor 1/2 for ADI split
    ry = alpha * dt / (2.0 * dy * dy)

    # tridiagonal coefficients for x-implicit stage: A_x = diag(1 + 2*rx) with off -rx
    ax = -rx * np.ones(nx_in - 1)
    bx = (1.0 + 2.0 * rx) * np.ones(nx_in)
    cx = -rx * np.ones(nx_in - 1)

    # tridiagonal coefficients for y-implicit stage
    ay = -ry * np.ones(ny_in - 1)
    by = (1.0 + 2.0 * ry) * np.ones(ny_in)
    cy = -ry * np.ones(ny_in - 1)

    # initial condition on grid (Ny, Nx). u[i,j] where i indexes y, j indexes x
    Xg, Yg = np.meshgrid(x, y)
    u = np.array(u0_func(Xg, Yg), dtype=float)
    if u.shape != (Ny, Nx):
        # try broadcasting
        u = u.reshape((Ny, Nx))

    # storage
    if save_all:
        U = np.zeros((Nt + 1, Ny, Nx), dtype=float)
        U[0] = u.copy()
    else:
        U = None

    # Precompute coordinate arrays for boundary function calls
    x_interior = x[1:-1]
    y_interior = y[1:-1]

    # time-stepping
    for n in range(Nt):
        t_n = tvec[n]
        t_np1 = tvec[n + 1]

        # evaluate boundary values at t_n and t_np1
        # left/right: functions of y
        g_left_n = np.asarray(bc_left_func(y, t_n), dtype=float).reshape(Ny)
        g_right_n = np.asarray(bc_right_func(y, t_n), dtype=float).reshape(Ny)
        g_left_np1 = np.asarray(bc_left_func(y, t_np1), dtype=float).reshape(Ny)
        g_right_np1 = np.asarray(bc_right_func(y, t_np1), dtype=float).reshape(Ny)

        # bottom/top: functions of x
        g_bottom_n = np.asarray(bc_bottom_func(x, t_n), dtype=float).reshape(Nx)
        g_top_n = np.asarray(bc_top_func(x, t_n), dtype=float).reshape(Nx)
        g_bottom_np1 = np.asarray(bc_bottom_func(x, t_np1), dtype=float).reshape(Nx)
        g_top_np1 = np.asarray(bc_top_func(x, t_np1), dtype=float).reshape(Nx)

        # Ensure boundary values are inserted into u for current time level t_n
        u[1:-1, 0] = g_left_n[1:-1]   # left boundary along interior y
        u[1:-1, -1] = g_right_n[1:-1]
        u[0, :] = g_bottom_n
        u[-1, :] = g_top_n

        # Evaluate source at t_n and t_np1 on interior nodes
        if source_func is not None:
            # allow source_func to accept meshgrid or coordinate arrays
            f_n = np.array(source_func(Xg, Yg, t_n), dtype=float)[1:-1, 1:-1]
            f_np1 = np.array(source_func(Xg, Yg, t_np1), dtype=float)[1:-1, 1:-1]
        else:
            f_n = np.zeros((ny_in, nx_in), dtype=float)
            f_np1 = np.zeros((ny_in, nx_in), dtype=float)

        # ---------- First half-step (implicit in x, explicit in y) ----------
        # For each interior y-row i (1..Ny-2) solve tridiagonal in x for u_star[i, 1:-1]
        u_star = u.copy()  # we'll fill interior values

        # Build RHS for each row: (I + r_y D_y) u^n + (dt/2)*f_n
        # For interior indices, compute:
        # RHS_row_j = (1 - 2*ry) * u[i,j] + ry*(u[i-1,j] + u[i+1,j]) + (dt/2)
