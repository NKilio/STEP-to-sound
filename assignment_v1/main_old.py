import numpy as np
import ngsolve as ng
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh, LinearOperator
from netgen.occ import Pnt, OCCGeometry 
import pypardiso
from scipy.integrate import cumulative_trapezoid
import matplotlib.pyplot as plt
from IPython.display import Audio
from ngsolve.webgui import Draw
import csv
from pathlib import Path
from types import SimpleNamespace


"""
    Kinda ugly way to make my code run for imported STEP files, by turning the whole
    script into a huge function, but as they say, if it works dont touch it !!
"""

def case(shape, material="steel", maxh=None, n_modes=51, n_rigid=6, strike_point=None, 
            radius=None, tau=1.0e-4, F0=100.0, direction=None, mic=None, duration=3.0):

    """ ----------------------------------Parameters-------------------------------------

    shape         STEP file from geometries dir
    material      name of a row in materials.csv
    n_modes       number of elastic modes to compute
    n_rigid       number of rigid modes (6 for a free solid)
    maxh          largest allowed element size 
    strike_point  strike point of impact (snapped to the nearest surface vertex)
    direction     strike direction
    radius        wodth of strike impact
    tau           strike contact time
    F0            strike force amplitude 
    mic           microphone position 
    duration      length of the sound
    
    -----------------------------------STEP-Import-------------------------------------"""

    path = Path(__file__).parent / "geometries" / shape  #since everything lives under the .../assignment directory
                                                              #this is hte easiest way to call the different geometries

    solid = OCCGeometry(str(path)).shape
    solid = solid.Scale(Pnt(0, 0, 0), 1e-3) #step files use mm, thus the conversion

    (x0, y0, z0), (x1, y1, z1) = solid.bounding_box   #the bounding box of the solid
    lo, hi = np.array([x0, y0, z0]), np.array([x1, y1, z1]) 

    centre = (lo + hi)/2    #center of the bounding box
    size = (hi - lo).max()  #the longest side of the bounding box
       

    """---------------Mesh---------------"""

    if maxh is None:  
        maxh = size / 10  #default maxh size if given no input   
    curve = 2
    mesh = ng.Mesh(OCCGeometry(solid).GenerateMesh(maxh=maxh))
    mesh.Curve(curve)


    """---------------------------------MATERIALS-Import---------------------------------"""
    
    with open(Path(__file__).parent / "materials.csv") as f:
        MATERIALS = {row["name"]: row for row in csv.DictReader(f)}

    mat = MATERIALS[material]    
    
    """--------Material-Properties--------"""

    E = float(mat["E"]) 
    nu = float(mat["nu"])
    rho = float(mat["rho"])  
    eta = float(mat["eta"])
    source = mat["source"]

    #Secons and first Lame parameters respectively
    mu =  E / (2 * (1 + nu))
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))    


    """----------------------Initializig-of-remaining-Nones---------------------------"""

    if radius is None:   #small but spanning some elements 
        radius = max(size / 20, maxh)

    if mic is None:   #if None, around 3,5 sizes away, multiplied by a random direction to 
                      #sidestep symmetry axes, which in testing sound off because of some 
                      #modes canceling out on symmetric solids
        rnd = np.array([np.sqrt(2), np.sqrt(3), 1.0])  #the random direction
        rnd = rnd / np.linalg.norm(rnd)  #normalized to not interfere with distance
        mic = centre + 3.5 * size * rnd


    """----------------------------Finite elements method------------------------------"""
    """Assembles the mass (M) and stifness (K) matrices from their weak forms. 
        Solves the generalized eigenvalue problem Kd=λMd using Shift inverse Lanczos
        around σ<0, slightly below zero and Cholesky factorization of K-σM. 
        Every pair of eigenvalue and eignvector is a mode of the solid, the 
        eigenvalue describing its frequency and the eigenvector it's shape. Drops the 
        first 6 rigid modes, as they are caused from the rigid motions of the solid,
        and have close to 0 elastic forces."""

    #The Finite Elements Space of polynomial order 2 (P2 elements)
    fes = ng.VectorH1(mesh, order=2)

    #2 tests functions on the fes
    u, v = fes.TnT()

    def strain(u):
        return ng.Sym(ng.Grad(u))  # ε =1/2(αναδελτα(u)+αναδελτα(u)^T)

    def stress(eps):
            return 2*mu*eps + lam*ng.Trace(eps)*ng.Id(3)  #σ = 2*μ*ε + λ*tr(ε)*I

        
    #The mass matrix assembled from it's bilinear form
    mass = ng.BilinearForm(fes)
    mass += rho * ng.InnerProduct(u, v) * ng.dx #weak form
    mass.Assemble()
    M_ng = mass.mat #as ngsolve matrix
    M = sp.csr_matrix(M_ng.CSR(), shape=(M_ng.height, M_ng.width), copy = True) #as a scipy sparse matrix

    #The stiffnes matrix assembled from it's bilinear form
    stiffness = ng.BilinearForm(fes)
    stiffness += ng.InnerProduct(stress(strain(u)), strain(v)) * ng.dx #weak form
    stiffness.Assemble()
    K_ng = stiffness.mat #as ngsolve matrix
    K = sp.csr_matrix(K_ng.CSR(), shape=(K_ng.height, K_ng.width), copy=True) #as a scipy sparse matrix


    shift_hz=20.0
    sigma = -(2 * np.pi * shift_hz) ** 2 
    def shifted_solver(K, M, sigma): 
        shifted = (K - sigma * M).tocsr()

        upper = sp.triu(shifted, format="csr")
        solver = pypardiso.PyPardisoSolver(mtype=2)
        solver.factorize(upper)

        def solve(b):
            return solver.solve(upper, b)
        return solve

    solve_shifted = shifted_solver(K, M, sigma)
    shifted_inverse = LinearOperator(K.shape, matvec=solve_shifted, dtype=float)
    omega2, vecs = eigsh(K, n_modes + n_rigid, M=M, sigma=sigma, which="LM", OPinv=shifted_inverse)
    del solve_shifted, shifted_inverse #huge space in RAM, in the GBs order    
    order = np.argsort(omega2)                  
    omega2, vecs = omega2[order], vecs[:, order]

    for k in range(vecs.shape[1]):
        d = vecs[:, k]
        vecs[:, k] = d / np.sqrt(d @ (M @ d)) 

    freqs = np.sqrt(np.abs(omega2)) / (2 * np.pi)
    rigid = freqs[:n_rigid]
    freqs = freqs[n_rigid:]
    vecs = vecs[:, n_rigid:]

    """---------------------------------Surface-------------------------------------"""
    """Extracts the surface points and their weighted normals and the surface triangles."""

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

    """---------------------------------Strike---------------------------------------------"""
    """ Models the strike of a hammer on the solid as a force with amplitude F0, 
        on space as a smooth gaussian centered on the contact point over the solid
        and on time as a half sine pulse.
        Each mode is modeled as an indepedent oscillator, and their response to 
        the strike is calculated with the use of Duhamel's integral."""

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

    """----Modal Response----"""

    #per mode constants
    zeta = eta / 2 #the damping
    w = 2 * np.pi * freqs #angular frequencies
    wd = w * np.sqrt(1 - zeta ** 2) #the damped frequency
    lamda = -zeta * w + 1j * wd  #lambda: e^(lam t) = decay * (cos + i sin), (1j = i)

    #the time frame
    fs = 44100 #the sampling frequency

    t = np.arange(int(duration * fs)) / fs #44100 sapmles per second, evenly space across the duration

    s = np.linspace(0.0, tau, 400) #discretization of contact time
    pulse_s = F0 * np.sin(np.pi * s / tau) #contact time modeled as a half sine pulse
    pulse_t = np.where(t <= tau, F0 * np.sin(np.pi * t / tau), 0.0) #duuring the contact the pulse is modeled
                            #as a half sine, after it there is no force

    #the responce of each mode at every sampling time
    # q   = np.zeros((len(freqs), len(t))) #they are not used anywhere else on thir own right now and are huge in memory
    # qd  = np.zeros((len(freqs), len(t))) #so they are not needed to be kept, only to calculate qdd
    qdd = np.zeros((len(freqs), len(t)))
    for k in range(len(freqs)):
        # Integral on the contact time of the pulse times e^{-λs}, calculated with the trapeziod rule
        #and returns the integral at every point as a cumsum
        S_tau = cumulative_trapezoid(pulse_s * np.exp(-lamda[k] * s), s, initial=0)

        #The integral on the sampling times as an interpolation of S_tau, split in real and imaginary parts.
        #For any t beyond tau interp returns S[-1] (the last value)
        S = np.interp(t, s, S_tau.real) + 1j * np.interp(t, s, S_tau.imag)

        expo = np.exp(lamda[k] * t) * S  # e^(lamda t) S(t)
        q_k   = b[k] / wd[k] * expo.imag  # amplitude --> q  = b/wd * Im(e^(lamda t) S)
        qd_k  = b[k] / wd[k] * (lamda[k] * expo).imag  # velocity --> q' = b/wd * Im(lamda e^(lamda t) S)
        qdd[k] = b[k] * pulse_t - 2 * zeta * w[k] * qd_k - w[k]**2 * q_k  # acceleration from -->
                                                        #--> q'' = b*F0*g(t) - 2*zeta*w*q' - w^2*q


    """---------------------------------Sound-----------------------------------------"""
    """Calculates the radiation weight of each mode on the microphone. THe sound is 
    produced by the acceleration of the surface. Considering each patch on the
    surface as radiating alone, the total pressure on the microphone is the
    integral over the surface, summed over every mode."""

    rho_air = 1.21      # kg/m³
    c_air = 343.0       # m/s

    grid_func = ng.GridFunction(fes)
    coefficients = grid_func.vec.FV().NumPy()
    normal_p = ng.specialcf.normal(3) #surface normal as an ngsolve function
    dist_mic = ng.sqrt((ng.x - mic[0]) ** 2 + (ng.y - mic[1]) ** 2 + (ng.z - mic[2]) ** 2)  #distance from the microphone 
                                                                                            #as ngsolve function
    """Radiation Weights"""
    W = np.zeros(len(freqs))
    for k, f in enumerate(freqs):
        if f < 0.45*fs: #audible frequencies
            mode_k = vecs[:, k]
            coefficients[:] = mode_k      #loads moad's k coefficients into grid_func
            dot = ng.InnerProduct(grid_func, normal_p)    #motion along the normal
            kr = 2 * np.pi * f / c_air * dist_mic  #the phase delay, as an ngsolve function
            real = ng.Integrate(dot * ng.cos(kr) / dist_mic, mesh, ng.BND, order=8)
            imag = ng.Integrate(dot * ng.sin(kr) / dist_mic, mesh, ng.BND, order=8)
            W[k] = rho_air / (4 * np.pi) * np.hypot(real, imag) #how strongly mode k reaches the microphone

    """Sound"""


    #same sampling as in strike for the same duration, (the "t")
    pressure = np.zeros_like(t) #the total pressure at each sample point
    for k in range(len(freqs)):
        if freqs[k] < 0.45 * fs:  #with 44100 sample per second, the biggest frequency that can be represented
                #is half of that (22050). 0,45*fs instead of 0,5*fs for safety
            #Also the human hearing limit is around 20kHz, so no reason to calculate above that
            pressure += W[k] * qdd[k]   # W[k]*qdd[k] --> mode k’s contribution to the pressure at the mic
                                    #Adds them up for every mode at every sampling time

    """-------------------Plots----------------"""


    #The graph looked jagged because the 44100 per seconnd sampling poitns were too little for the first 10 periods
    #of the lowest mode: about 10/5000 = 2 ms in total. Now it uses a new q for the specified time frame.
    #damping_boost added for animation purposes
    def q_probe(times, damping_boost=1.0):
        z = zeta * damping_boost  #damping boosted
        wd_b = w * np.sqrt(1 - z**2) #new w_d
        lamda_b = -z * w + 1j * wd_b #new lamda
        
        q_out = np.zeros((len(freqs), len(times)))
        
        for k in range(len(freqs)):
            S_tau = cumulative_trapezoid(pulse_s * np.exp(-lamda_b[k] * s), s, initial=0)
            S = np.interp(times, s, S_tau.real) + 1j * np.interp(times, s, S_tau.imag)
            E = np.exp(lamda_b[k] * times) * S 
            q_out[k]   = b[k] / wd_b[k] * E.imag 
        return q_out


    def probe_plot(periods = 10):
        t_fine = np.linspace(0, periods / freqs [0], 4000)     #4000 sampling points in the 'periods' periods time
        q_out = q_probe(t_fine)

        #motion of the strike point along the strike direction, all modes together
        probe_modes = D[:, i, :] @ d      #how much each mode moves the strike point along d
        u_probe = probe_modes @ q_out    #sum over modes of probe_modes[k] * q_out[k]
        
        fig, ax = plt.subplots(figsize=(11, 3))
        ax.plot(t_fine * 1e3, u_probe * 1e6, lw=0.8)
        ax.set(xlabel="t [ms]", ylabel="displacement [μm]",
            title="motion at the strike point")
        fig.tight_layout()
        plt.show()

    """--------------ngsolve-widgets----------"""

    #settings for the webgui
    look = {                              
        "Colormap": {"ncolors": 64}, # smooth gradient
        "Objects": {"Wireframe": True, "Edges": False, "Axes": False},  #no weird initial lines
        "subdivision": 3,  # smoother curved surfaces
    }


    #animation of mode k
    def animate_mode(k, exaggeration=0.1, n_frames=40):
        biggest = np.linalg.norm(D[k], axis=-1).max()   #norm of the displacmetns (takes the max)
        scale = exaggeration * size / biggest     #scale is porpotional to the biggest displacment

        frames = ng.GridFunction(fes, multidim=0)  #builds something like a flpibook
        frame = ng.GridFunction(fes)  #every frame of it
        for j in range(n_frames):
            swing = np.cos(2 * np.pi * j / n_frames) #the oscillation, the time part of the mode's movement 
                                                    #slowed down (noone can see 5000hz swings), without damping
            frame.vec.FV().NumPy()[:] = swing * vecs[:, k] * scale #loads the moad into the frame
            frames.AddMultiDimComponent(frame.vec) #copies it into the flipbook

        Draw(frames, mesh, deformation=True, animate=True, interpolate_multidim=True,
            autoscale=False, min=0, max=exaggeration * size, settings = look)


    #experiment with the strike vector as well

    hit = points[i]   # the struck surface vertex i
    arrow_start = hit - 0.2 * size * d    # 20 % of the size away, outside the sphere

    strike_dot = {"type": "points", "position": list(hit), "size": 15,
                                "color": "black", "name": "strike point"}     #strike point
    strike_line = {"type": "lines", "position": list(arrow_start) + list(hit),
                                "color": "black", "name": "strike direction"}   #strike direction

    def show_strike():
        Draw(gauss / total, mesh, settings=look, objects=[strike_dot, strike_line])


    def animate_strike_mode(k, exaggeration=0.1, n_frames=20):
        biggest = np.linalg.norm(D[k], axis=-1).max()    
        scale = exaggeration * size / biggest       

        frames = ng.GridFunction(fes, multidim=0)
        frame = ng.GridFunction(fes)
        for j in range(n_frames):
            swing = np.cos(2 * np.pi * j / n_frames)
            frame.vec.FV().NumPy()[:] = swing * vecs[:, k] * scale
            frames.AddMultiDimComponent(frame.vec)

        Draw(frames, mesh, deformation=True, animate=True, interpolate_multidim=True,
            autoscale=False, min=0, max=exaggeration * size, settings = look, objects=[strike_dot, strike_line])



    #the full movement

    def animation_full(duration = 2e-3, n_frames = 60, exaggeration = 0.05):
        times = np.linspace(0, duration, n_frames)  #same idea as the refined graph for the use of q_probe
        U = vecs @ q_probe(times)
        scale = exaggeration * size / np.abs(U).max() #largest single displacement value, over all unknowns and frames

        frames = ng.GridFunction(fes, multidim=0)
        frame = ng.GridFunction(fes)

        for j in range (n_frames):
            frame.vec.FV().NumPy()[:] = U[:, j] * scale  
            frames.AddMultiDimComponent(frame.vec)

        Draw(frames, mesh, deformation=True, animate=True, interpolate_multidim=True,
            autoscale=False, min=0, max=exaggeration * size, settings=look,
            objects=[strike_dot, strike_line])  


    def animation_full_damped(duration = 2e-3, n_frames = 60, exaggeration = 0.05, fade=0.001):
        w0 = 2 * np.pi * freqs[0]                            
        damping_boost = np.log(1 / fade) / (zeta * w0 * duration) #The modes fade on a factor of e^(-ζωt) wothout the damping boost
                #e^(-(db)*ζωt) with it. fade --> target energy of the motion after the "duration". Solving the equatio
                #e^(-(db)*ζωt) = fade gives the target damping boost

        times = np.linspace(0, duration, n_frames)  #same idea as the refined graph for the use of q_probe
        U = vecs @ q_probe(times, damping_boost)
        scale = exaggeration * size / np.abs(U).max() #largest single displacement value, over all unknowns and frames

        frames = ng.GridFunction(fes, multidim=0)
        frame = ng.GridFunction(fes)

        for j in range (n_frames):
            frame.vec.FV().NumPy()[:] = U[:, j] * scale  
            frames.AddMultiDimComponent(frame.vec)

        Draw(frames, mesh, deformation=True, animate=True, interpolate_multidim=True,
            autoscale=False, min=0, max=exaggeration * size, settings=look,
            objects=[strike_dot, strike_line])    

    return SimpleNamespace(**locals())     
    
       