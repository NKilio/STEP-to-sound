import os
os.environ.setdefault("KMP_BLOCKTIME", "0") #black optimization magic
from threadpoolctl import threadpool_limits, threadpool_info #black optimization magic 
import numpy as np
import ngsolve as ng
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh, LinearOperator
from scipy.integrate import cumulative_trapezoid
from sksparse.cholmod import cho_factor
import pypardiso
from netgen.occ import Pnt, OCCGeometry 
import csv
from pathlib import Path
from types import SimpleNamespace
import checks



def load_geometry(shape):
    """
    Loads a STEP file

    Parameters
    -----------
    shape: str
        File name of the STEP file

    Returns
    --------
    solid: netgen.occ.TopoDS_Shape
        The geometry scaled to meters
    centre: ndarray, spahe(3,) 
        Centre of solid's bounding box
    size: float 
        Longest side of the bounding box
    """         
    path = Path(__file__).parent / "geometries" / shape  #since everything lives under the .../assignment directory
                                                              #this is hte easiest way to call the different geometries
    #checks if the file path exists                                                         
    checks.check_geometry(path)

    solid = OCCGeometry(str(path)).shape
    solid = solid.Scale(Pnt(0, 0, 0), 1e-3) #step files use mm, thus the conversion

    checks.check_solid(solid, shape) #checks if the solid consists of anything other that 1 solid body

    (x0, y0, z0), (x1, y1, z1) = solid.bounding_box   #the bounding box of the solid
    lo, hi = np.array([x0, y0, z0]), np.array([x1, y1, z1]) 

    centre = (lo + hi)/2    #center of the bounding box
    size = (hi - lo).max()  #the longest side of the bounding box

    checks.check_size(size, shape) #checks the size of the solid
    return solid, centre, size


def make_mesh(solid, maxh, size, order=2):
    """
    Meshes the solid

    Parameters
    ----------
    solid: netgen.occ.TopoDS_Shape
        The solid's geometry
    maxh: float
        The biggest allowed size of an eement of the mesh
    size: float
        Longest side of the bounding box
    order: int
        The order of the elements

    Returns
    -------
    mesh: ngsolve.Mesh
        Thetrahedral mesh of the solid
    maxh: float
        The biggest allowed size of an element of the mesh
    """
    checks.check_maxh(maxh, size) #checks if the mesh is too coarse

    if maxh is None:  
        maxh = size / 10  #default maxh size if given no input   
    mesh = ng.Mesh(OCCGeometry(solid).GenerateMesh(maxh=maxh))
    mesh.Curve(order + 1) #the "+1" helps with the geometry error
    return mesh, maxh

def mesh_size(mesh, order):
    """
    Measured element size of a mesh.
    Each element's size is the edge of a regular tetrahedron with the same volume.

    Parameters
    ----------
    mesh: ngsolve.Mesh
        Thetraaahedral mesh of the solid
    order: int
        The order of the elements

    Returns
    -------
    median, largest, power mean (the volume-weighted mean of h^(2p), back to a length:
    the global size that matches how the error builds up for order p)
    """
    volumes = ng.Integrate(ng.CoefficientFunction(1), mesh, element_wise=True).NumPy()
    sizes = np.cbrt(6 * np.sqrt(2) * volumes)
    power = (np.sum(volumes * sizes ** (2 * order)) / np.sum(volumes)) ** (1 / (2 * order))
    return np.median(sizes), sizes.max(), power


def load_material(material):
    """
    Laods the solid's material from a csv file.

    Parameters
    -----------
    material: str
        The name of the material on the csv file
    
    Returns
    -------
    E: float
        Young's modulus
    nu: float
        Poisson's ratio
    rho: float
        DEnsity
    eta: float 
        Loss factor
    mu: float
        Second Lame's parameter
    lam: float
        First Lame's parameter
    """
    with open(Path(__file__).parent / "materials.csv") as f:
        MATERIALS = {row["name"]: row for row in csv.DictReader(f)}

    #checks if the material exists
    checks.check_material(material, MATERIALS)
    mat = MATERIALS[material]

    E = float(mat["E"]) 
    nu = float(mat["nu"])
    rho = float(mat["rho"])  
    eta = float(mat["eta"])
    source = mat["source"]

    #checks if the material's values make physical sense
    checks.check_material_values(material, E, nu, rho, eta)

    #Secons and first Lame parameters respectively
    mu =  E / (2 * (1 + nu))
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))        
    return(E, nu, rho, eta, mu, lam)


def shifted_solver(K, M, sigma): 
    """
    Factorise K - sigma*M once and return a function that solves with it.

    The shifted matrix is symmetric positive definite for sigma < 0 so it is factorised 
    with a sparse Cholesky decomposition (CHOLMOD, from scikit-sparse).

    Parameters
    ----------
    K: scipy.sparse.csr_matrix, shape (ndof, ndof)
        Stiffnes matrix
    M: scipy.sparse.csr_matrix, shape (ndof, ndof)
        Mass matrix
    sigma: float
        Shift, slightly below zero

    Returns
    -------
    solve: callable
        solve(b) returns x with (K - sigma*M) x = b, reusing the factorisation.
        Used as the shift-invert operator for eigsh.
    """
    shifted = (K - sigma * M).tocsc()
    factor = cho_factor(shifted) 

    def solve(b):
        return factor.solve(b)

    return solve


def solve_modes(mesh, mu, lam, rho, n_modes, n_rigid, order=2):
    """
    Compute the lowest vibration modes of the solid.

    Assemblles the mass and stiffnes matrices with the P2 elements, solves the generalized 
    eigenproblem with shift0invert Lanczos, sort the modes, dropes the n_rigid rigid modes and 
    normalizes the such as (d^T)*M*d=1.

    Parameters
    ----------
    mesh: ngsolve.Mesh
        Thetraaahedral mesh of the solid
    mu: float
        Second Lame's parameter
    lam: float
        First Lame's parameter
    rho: float
        Density
    n_modes: int
        Number of elastic modes to be kept
    n_rigid: int
        Number of rigid modes to be dropped
    orded: int
        The element's order

    Returns
    -------
    fes: ngsolve.VectorH1
        The second order finite elements space  
    freqs: ndarray, shape (n_modes,)
        Elastic mode's frequencies in increasing order
    vecs: ndarray, shape (ndof, n_modes)
        M-normalised mode shapes
    rigid: ndarray, shape (n_rigid,)
        Frequencies of the dropped rigid modes. Kept as a check
        as they should be close to 0.

    """

    #The Finite Elements Space of polynomial order 2 (P2 elements)
    fes = ng.VectorH1(mesh, order=order)

    checks.check_n_modes(n_modes, n_rigid, fes.ndof) #checks that n_modes+n_rigid<unknowns

    #Trial and test functions
    u, v = fes.TnT()

    def strain(u):
        return ng.Sym(ng.Grad(u))  # ε =1/2(αναδελτα(u)+αναδελτα(u)^T)

    def stress(eps):
        return 2*mu*eps + lam*ng.Trace(eps)*ng.Id(3)  #σ = 2*μ*ε + λ*tr(ε)*I

        
    #The mass matrix assembled from it's bilinear form
    mass = ng.BilinearForm(fes)
    mass += rho * ng.InnerProduct(u, v) * ng.dx(bonus_intorder=2 )#weak form. The bonus_intorder because more accurate
                                                                      #integration is needed for compairing small errors
    mass.Assemble()
    M_ng = mass.mat #as ngsolve matrix
    M = sp.csr_matrix(M_ng.CSR(), shape=(M_ng.height, M_ng.width), copy = True) #as a scipy sparse matrix

    #The stiffnes matrix assembled from it's bilinear form
    stiffness = ng.BilinearForm(fes)
    stiffness += ng.InnerProduct(stress(strain(u)), strain(v)) * ng.dx(bonus_intorder=2)#weak form
    stiffness.Assemble()
    K_ng = stiffness.mat #as ngsolve matrix
    K = sp.csr_matrix(K_ng.CSR(), shape=(K_ng.height, K_ng.width), copy=True) #as a scipy sparse matrix

    shift_hz=20.0
    sigma = -(2 * np.pi * shift_hz) ** 2 

    solve_shifted = shifted_solver(K, M, sigma)

    shifted_inverse = LinearOperator(K.shape, matvec=solve_shifted, dtype=float)

    v0 = np.random.default_rng(0).standard_normal(K.shape[0])

    #black optimization magic
    openblas = {lib["prefix"]: 2 for lib in threadpool_info() if lib["internal_api"] == "openblas"}
    with threadpool_limits(limits=openblas):
        omega2, vecs = eigsh(K, n_modes + n_rigid, M=M, sigma=sigma, which="LM", OPinv=shifted_inverse, tol=1e-10, v0=v0)
        #1e-10 is far below the FEM error, and avoids a restart
    
    del solve_shifted, shifted_inverse #drops the shifted matrix the solver still holds (the factorisation is freed above)   
    sort = np.argsort(omega2)                  
    omega2, vecs = omega2[sort], vecs[:, sort]

    freqs = np.sqrt(np.abs(omega2)) / (2 * np.pi)
    rigid = freqs[:n_rigid]
    freqs = freqs[n_rigid:]
    vecs = vecs[:, n_rigid:]
    return(fes, freqs, vecs, rigid)


def extract_surface(mesh, fes, vecs):
    """
    Exctracts the boundary surface and the mode shapes on it.
    Surface triangles are renumbered to use only surface vertices and oriented
    such as every normal points outwards. 

    Parameters
    -----------
    mesh: ngsolve.Mesh
        Thetraaahedral mesh of the solid
    fes: ngsolve.VectorH1
        The second order finite elements space 
    vecs: ndarray, shape (ndof, n_modes)
        M-normalised mode shapes

    Returns
    -------
    points : ndarray, shape (n_points, 3)
        Coordinates of the surface vertices
    tris: ndarray, shape (n_tris, 3)
        Surface triangles as row indices into points
    point_normals: ndarray, shape(n_points, 3)
        Outward unit normals at each surface vertex
    areas: ndarray, shape (n_tris, )
        Area of each surface triangle
    vertex_ids: ndarray, shape (n_points, )
        Mesh vertex number of each point
    D: ndarray, shape (n_modes, n_points, 3)
        Displacment of each surface vertex for every mode 
    """
    #v.point is the vertex coordinates (x, y, z), while v.nr is the vertex number (index) in the mesh
    all_points = np.array([v.point for v in mesh.vertices], dtype=float)

    #mesh.Elements(ng.BND) are the surface triangles, while
    #mesh.Elements(ng.VOL) are the tetrahedra
    tris = np.array([[v.nr for v in el.vertices] for el in mesh.Elements(ng.BND)]) 

    opposite = {}
    for el in mesh.Elements(ng.VOL):
        v0, v1, v2, v3 = [v.nr for v in el.vertices] #each tetrahedra 4 vetreces  
        opposite[frozenset((v0, v2, v3))] = v1
        opposite[frozenset((v0, v1, v3))] = v2
        opposite[frozenset((v0, v1, v2))] = v3
        opposite[frozenset((v1, v2, v3))] = v0
    inside = np.array([all_points[opposite[frozenset(t)]] for t in tris]) #inside vertex of each surface 
                                                                        #triangle's tretrahedral element

    vertex_ids = np.unique(tris) #mesh numbers of the surface vertices (= each verex on a surface triangle)
    new_number = np.full(len(all_points), -1) #an array of -1
    new_number[vertex_ids] = np.arange(len(vertex_ids))  #only surface verteces become non -1
    points = all_points[vertex_ids] #keeps the coordinated of only the surface vertices
    tris = new_number[tris] #the triangles in the new numbering

    p0, p1, p2 = points[tris[:, 0]], points[tris[:, 1]], points[tris[:, 2]]  #The coordinates of the triangles vertices
    normal = np.cross(p1 - p0, p2 - p0) #triangles normals
    faces_in = np.sum(normal * (inside - p0), axis=1) > 0 #checks whether the normal afaces inside (normal (dot) "inside direction">0) 
                                                        #Keeps them as a boolean mask
    tris[faces_in] = tris[faces_in][:, [0, 2, 1]]   #changes the orientation of the vertices such as every triangle with an inside facing
                                                    #normal. faces outwards
    normal[faces_in] *= -1          #gives the inside facing normals the oppostie direction (outside)

    length = np.linalg.norm(normal, axis=1)
    areas = 0.5 * length #area formula
    tri_normals = normal / length[:, None]  #normalizing the normals :D

    point_normals = np.zeros_like(points) #for a point, the sum of the normals of the triangles that share it, weighted by their area 
                                        #calcluated in the following loop
    for t in range(len(tris)):
        weighted = tri_normals[t] * areas[t]
        for p in tris[t]:
            point_normals[p] += weighted

    for p in range(len(points)):
        point_normals[p] /= np.linalg.norm(point_normals[p]) #normalizing the point normals :D

    #the number unknowns per direction. fes.ndof = 3*(#unknowns per direction), one per mesh vertex + one per edge
    n = fes.ndof // 3      
    #vecs keep the displacments as blocks of x, y, z coordinates. The first n are the x-displacments, vertices first then edges etc.
    #This loop "slices" these blocks, and turns the 2D (matrix of blocks) into a 3D array (cube, where each 
    #slice along each depth is the correspondiing block). Only surface vertices are picked (no edges, no inside)
    D = np.empty((vecs.shape[1], len(points), 3)) 
    for c in range(3):
        D[:, :, c] = vecs[c * n + vertex_ids, :].T  
    return(points, tris, point_normals, areas, vertex_ids, D)   


def strike_force(mesh, fes, vecs, points, point_normals, strike_point, direction, radius):
    """
    Builds the spatial force of the hammer's impact on the solid.
    The strike point is snapped into the nearest surface vertex. THe foce is modeled as a Gaussian volume density
    around the snapped vertex, normalised totaling 1N.

    Parameters
    ----------
    mesh: ngsolve.Mesh
        Thetraaahedral mesh of the solid
    fes: ngsolve.VectorH1
        The second order finite elements space
    vecs: ndarray, shape (ndof, n_modes)
        M-normalised mode shapes
    points : ndarray, shape (n_points, 3)
        Coordinates of the surface vertices 
    point_normals: ndarray, shape(n_points, 3)
        Outward unit normals at each surface vertex
    strike_point: array_like, shape(3, ), or None
        The strike point
    direction: array_like, shape(3, ), or None 
        The strike's direction
    radius: float
        Width of the Gaussian patch, ie the radius of the hammer

    Returns
    -------
    i: int
        Index of the struck surface vertex
    d: ndarray, shape (3, )
        Unit strike direction
    F: ndarray, shape (ndof, )
        Load vector of the 1N force
    b: ndarray, shape (n_modes, )
        Modal forces b_k = (d_k^T)*F, ie how strongly the strike excites each mode
    density: ngsolve.CoefficientFunction
        Force density of the 1N strike
    """
    if strike_point is None: #LETS GO GAMBLING, LETS GO GAMBLING !!!!!
        rng = np.random.default_rng()
        roulette = rng.integers(len(points))
        strike_point = points[roulette]

    i = np.argmin(np.linalg.norm(points - np.array(strike_point), axis=1))  # which surface vertex is at strike_point

    if direction is None:
        direction = -point_normals[i]

    d = np.asarray(direction, float)  #asarray needed in case of given direction
                                                                     #on None case, point_normals is already an nparray
    d = d / np.linalg.norm(d)  #normalizing the direction vector

    x00, y00, z00 = points[i]  #the *00 because *0 are already defined. Doesnt matter really just for me.
    gauss = ng.exp(-((ng.x - x00) ** 2 + (ng.y - y00) ** 2 + (ng.z - z00) ** 2) / radius ** 2) #The Gaussian
    total = ng.Integrate(gauss, mesh, order=8)  #The integral of the Gaussian over the volume of the solid

    #Calculates the share of a 1N over every unknown
    v = fes.TestFunction() #Test function, stands for each basis function
    d_cf = ng.CF(tuple(d)) #ng object
    lf = ng.LinearForm(fes) 
    lf += (gauss / total) * d_cf * v * ng.dx(bonus_intorder=4) #How mych of the push lands on each basis function
    lf.Assemble()   
    F = lf.vec.FV().NumPy().copy() #translates to NumPy

    b = vecs.T @ F #models how much the strike exites each mode
    density = gauss/total
    return(i,d,F,b,density)



def exp_table(lam, n, fs):
    """
    A cool way to do e^{λt} for t=[1,....,n] more efficiently. Instead of taking all the exponential we cut the list t into blocks
    and calculate the exponential at the start of every block e^(λ*t0) and at the inside for the first block e^(λ*t)
    Then instead of n exponentials, if a=int(np.sqrt(n)) we need to caclulate ⌈n/a⌉ + a exponentials and then do ⌈n/a⌉*a 
    multipications. In total we calculate (2a exponentials + (n+3a) multiplications) which is faster than (n exponentials) for n>=400
    """
    block = max(1, int(np.sqrt(n)))
    blocks = -(-n // block) #number of blocks rounded up (⌈n/1024⌉)
    inside = np.exp(lam * np.arange(block) / fs) #e^(lam tau) inside one block
    starts = np.exp(lam * np.arange(blocks) * block / fs)  #e^(lam t0) at every block start
    return (starts[:, None] * inside[None, :]).ravel()[:n]


def modal_response(freqs, eta, b, tau, F0, duration):
    """
    Response of every mode to the strike, sampled for audio.
    Each mode is modeled as an indepedent oscillator, and is solved exactly using Duhamel's integral.

    Parameters
    ----------
    freqs: ndarray, shape (n_modes,)
        Elastic mode's frequencies in increasing order
    eta: float 
        Loss factor
    b: ndarray, shape (n_modes, )
        Modal forces b_k = (d_k^T)*F, ie how strongly the strike excites each mode
    tau: float
        Contact time of the strike
    F0: float
        Peak force of the strike
    duration: float
        Length of the signal

    Returns
    -------
    fs: int
        Sampling rate, 44100 Hz
    t: ndarray, shape (n_samples, )
        Sample times, 0 to duration in steps oof 1/fs.
    s: ndarray, shape (400, )
        Fine time grid over the contact.
    pulse_s: ndarray, shape (400, )
        The force pulse on the "s" grid.
    qdd: ndarray, shape (n_modes, n_samples)
        Modal accelerations at the sample times.
    """
    #per mode constants
    zeta = eta / 2 #the damping
    w = 2 * np.pi * freqs #angular frequencies
    wd = w * np.sqrt(1 - zeta ** 2) #the damped frequency
    lamda = -zeta * w + 1j * wd  #lambda: e^(lam t) = decay * (cos + i sin), (1j = i)

    #the time frame
    fs = 44100 #the sampling frequency

    t = np.arange(int(duration * fs)) / fs #44100 sapmles per second, evenly space across the duration

    s = np.linspace(0.0, tau, 400) #discretization of contact time
    pulse_s = F0 * np.sin(np.pi * s / tau) #force modeled as a half sine pulse
    pulse_t = np.where(t <= tau, F0 * np.sin(np.pi * t / tau), 0.0) #duuring the contact the pulse is modeled
                                                                                         #as a half sine, after it there is no force
    #a True/False array, True while there is still contact
    in_contact = t <= s[-1]
    #the contact time
    t_c = t[in_contact]

    #the responce of each mode at every sampling time
    qdd = np.zeros((len(freqs), len(t)))
    #qdd a quarter period later, for the arrival phase at the mic
    qdd_quad = np.zeros((len(freqs), len(t))) 

    for k in range(len(freqs)):
        # Integral on the contact time of the pulse times e^{-λs}, calculated with the trapeziod rule
        #and returns the integral at every point as a cumsum
        S_tau = cumulative_trapezoid(pulse_s * np.exp(-lamda[k] * s), s, initial=0)

        #after the conta ends the integral stops expanding and has the value of S_tau[-1], the last value during contact time.
        #the array is as such prefilled by S_tau[-1] and onyl the values during the contact get updated
        S = np.full(len(t), S_tau[-1]) 
        S[in_contact] = np.interp(t_c, s, S_tau) #during contacct

        expo = exp_table(lamda[k], len(t), fs) * S # e^(lamda t)*S(t) with the exponential table
        qdd[k] = b[k] / wd[k] * (lamda[k] ** 2 * expo).imag + b[k] * pulse_t  #--> q'' = b/wd * Im(lamda^2 e^(lamda t) S) + b*F0*g(t)
                                                                              #the exact formula for qdd
        qdd_quad[k] = -b[k] / wd[k] * (lamda[k] ** 2 * expo).real   #imaginary part of the complex qdd

    return(fs, t, s, pulse_s, qdd, qdd_quad)


def radiation_weights(mesh, fes, vecs, freqs, mic, fs): 
    """
    complex, size = pressure per unit modal acceleration, angle = arrival phase.
    How strongly each mode radiates to the microphone and at what angle.
    Each surface patch is treated as a point source.

    Parameters
    ----------
    mesh: ngsolve.Mesh
        Thetrahedral mesh of the solid
    fes: ngsolve.VectorH1
        The second order finite elements space
    vecs: ndarray, shape (ndof, n_modes)
        M-normalised mode shapes
    freqs: ndarray, shape (n_modes,)
        Elastic mode's frequencies in increasing order
    mic: array_like, shape (3, )
        Microphone's position. 
    fs: int
        Sampling rate, 44100 Hz

    Returns
    -------
    W: ndarray, shape (n_modes, )
        Pressure at the microphone per unit modal acceleration of each mode
    """    
    rho_air = 1.21      # kg/m³
    c_air = 343.0       # m/s

    grid_func = ng.GridFunction(fes)
    coefficients = grid_func.vec.FV().NumPy()
    normal_p = ng.specialcf.normal(3) #surface normal as an ngsolve function
    dist_mic = ng.sqrt((ng.x - mic[0]) ** 2 + (ng.y - mic[1]) ** 2 + (ng.z - mic[2]) ** 2)  #distance from the microphone 
                                                                                            #as ngsolve function
    """Radiation Weights"""
    W = np.zeros(len(freqs), dtype=complex)
    for k, f in enumerate(freqs):
        if f < 0.45*fs: #audible frequencies
            mode_k = vecs[:, k]
            coefficients[:] = mode_k      #loads moad's k coefficients into grid_func
            dot = ng.InnerProduct(grid_func, normal_p)    #motion along the normal
            kr = 2 * np.pi * f / c_air * dist_mic  #the phase delay, as an ngsolve function
            integral = ng.Integrate(dot * ng.exp(-1j * kr) / dist_mic, mesh, ng.BND, order=8)
            W[k] = rho_air / (4 * np.pi) * integral #how strongly mode k reaches the microphone and at what angle

    return W


def total_pressure(W, qdd, qdd_quad, freqs, fs, t):
    """
    Sound's pressure at the microphone, calcculated form the sum  of all mode's contributions
    for the audible modes(the ones with frequencies below 0.45*fs)

    Parameters
    ----------
    W: ndarray, shape (n_modes, )
        Radiation weights: pressure at the microphone per unit modal acceleration of each mode
    qdd: ndarray, shape (n_modes, n_samples)
        Modal accelerations at the sample times.
    qdd_quad: ndarray, shape (n_modes, n_samples)
        The same accelerations a quarter period later (imaginary part of the complex acceleration).
    freqs: ndarray, shape (n_modes,)
        Elastic mode's frequencies in increasing order
    fs: int
        Sampling rate, 44100 Hz
    t: ndarray, shape (n_samples, )
        Sample times, 0 to duration in steps oof 1/fs.

    Returns
    -------
    pressure: ndarray, shape (n_samples, )
        Sound's pressure at the microphone.
    """
    #one value per sample time t (the 44.1 kHz grid from modal_response)
    pressure = np.zeros_like(t) #the total pressure at each sample point
    for k in range(len(freqs)):
        if freqs[k] < 0.45 * fs:  #with 44100 sample per second, the biggest frequency that can be represented
                #is half of that (22050). 0,45*fs instead of 0,5*fs for safety
            #Also the human hearing limit is around 20kHz, so no reason to calculate above that
            pressure += W[k].real * qdd[k] - W[k].imag * qdd_quad[k]   #Re(W_k * (qdd_k + i qdd_quad_k))

    return pressure


def case(shape, material="steel", maxh=None, order=2, n_modes=51, n_rigid=6, strike_point=None,
         radius=None, tau=1.0e-4, F0=100.0, direction=None, mic=None, duration=3.0, viewer=None, verbose=True):
    """
    Runs the whole pipeline:
    
    Loads a STEP file and the material -> mesh -> computes the modes -> extracts the surface ->
    ->builds the strike -> computes each mode's response and  its radiation to the mic.

    Parameters
    ----------
    shape: str
        File name of the STEP file
    material: str
        The name of the material on the csv file
    maxh: float
        The biggest allowed size of an eement of the mesh
        Default: size/10
    order: int
        The elememt's order
    n_modes: int
        Number of elastic modes to be kept
    n_rigid: int
        Number of rigid modes to be dropped
    strike_point: array_like, shape(3, ), or None
        The strike point
    radius: float
        Width of the Gaussian patch, ie the radius of the hammer
        Default: max(size/20, maxh)
    tau: float
        Contact time of the strike
    F0: float
        Peak force of the strike
    direction: array_like, shape(3, ), or None 
        The strike's direction
    mic: array_like, shape (3, )
        Microphone's position. 
        Default: 3.5*size away from the centre of the bounding box,
        along a slanded direction (√2, √3, 1) to stay off the solid's symmetry planes.
    duration: float
        Length of the signal
    viewer: str
        Deafult viewer option
        Default: webgui

    Returns
    -------
    res: SimpleNamespace
        Every variable of the run
    """
    if viewer is None:
        viewer = "webgui"    

    #checks the case's arguments
    checks.check_inputs(viewer, maxh, order, n_modes, n_rigid, radius, tau, 
                F0, duration, strike_point, direction, mic)    

    E, nu, rho, eta, mu, lam = load_material(material)
    solid, centre, size = load_geometry(shape)

    mesh, maxh = make_mesh(solid, maxh, size, order)

    if radius is None:
        radius = max(size / 20, maxh)
    if mic is None:
        rnd = np.array([np.sqrt(2), np.sqrt(3), 1.0])
        mic = centre + 3.5 * size * rnd / np.linalg.norm(rnd)

    fes, freqs, vecs, rigid = solve_modes(mesh, mu, lam, rho, n_modes, n_rigid, order)
    checks.check_rigid(rigid, freqs) #checks if the droped rigid modes are close to 0Hz
    f_ok = checks.check_resolution(freqs, mu, rho, maxh, order) #checks if the higher modes resolve well    
    points, tris, point_normals, areas, vertex_ids, D = extract_surface(mesh, fes, vecs)
    checks.check_mic(mic, centre, points, size) #checks the microphone's position    
    i, d, F, b, density = strike_force(mesh, fes, vecs, points, point_normals, strike_point, direction, radius)
    checks.check_strike(points, i, strike_point, radius, maxh, size, d, point_normals, limit=0.3) #checks the strike
    fs, t, s, pulse_s, qdd, qdd_quad = modal_response(freqs, eta, b, tau, F0, duration)
    W = radiation_weights(mesh, fes, vecs, freqs, mic, fs)
    pressure = total_pressure(W, qdd, qdd_quad, freqs, fs, t)
    checks.check_sound(pressure, W, freqs, fs) #checks the sound

    return SimpleNamespace(**locals())


def strike_again(res, strike_point=None, direction=None, radius=None, tau=None, F0=None):
    """
    Strike the same solid again without recomputing the modes, the surface or the radiation.
    None arguments keep the values of res.
    Returns a new result, res itself isn't changed.

    Parameters
    ----------
    res: SimpleNamespace
        Evything a case computes
    strike_point: array_like, shape(3, ), or None
        The strike point
    direction: array_like, shape(3, ), or None 
        The strike's direction  
    tau: float
        Contact time of the strike
    F0: float
        Peak force of the strike

    Returns
    -------
    new: SimpleNamespace      
    """
    if radius is None:
        radius = res.radius
    if tau is None:
        tau = res.tau
    if F0 is None:
        F0 = res.F0

    checks.check_inputs(res.viewer, res.maxh, res.order, len(res.freqs), res.n_rigid, radius, tau, F0,
                res.duration, strike_point, direction, res.mic) #checks the inputs

    i, d, F, b, density = strike_force(res.mesh, res.fes, res.vecs, res.points, res.point_normals,
                                       strike_point, direction, radius)
    checks.check_strike(res.points, i, strike_point, radius, res.maxh, res.size, d, res.point_normals) #checks the strike
    fs, t, s, pulse_s, qdd, qdd_quad = modal_response(res.freqs, res.eta, b, tau, F0, res.duration)
    pressure = total_pressure(res.W, qdd, qdd_quad, res.freqs, fs, t)

    new = SimpleNamespace(**vars(res)) #a copy of res

    #.__dict__.update updates only the chosen entries in the new one
    new.__dict__.update(strike_point=strike_point, direction=direction, radius=radius, tau=tau, F0=F0, i=i, d=d, F=F, 
                        b=b, density=density, fs=fs, t=t, s=s, pulse_s=pulse_s, qdd=qdd, qdd_quad=qdd_quad, pressure=pressure)    
    checks.check_sound(pressure, res.W, res.freqs, fs)
    return new    


