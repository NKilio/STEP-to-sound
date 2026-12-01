import numpy as np
from scipy.special import spherical_jn
from scipy.optimize import brentq
from IPython.display import display, Markdown
from main import load_material, load_geometry, make_mesh, solve_modes, extract_surface


def lamb_torsional(n, mu, rho, R):
    """
    Calculate the exact frequencies of torsional groups of order n.

    Parameters
    ----------
    n: int
        Order of the torsional group
    mu: float
        Second Lame's parameter
    rho: float
        Desity
    R: float
        Radius of the sphere

    Returns
    -------
    x * np.sqrt(mu/rho) / (2*np.pi*R): float
        The exact frequency of the torsional modes of order n in Hz

    """
    def g(x): #the frequency equations for the torsional modes of order n
        return (n - 1) * spherical_jn(n, x) - x * spherical_jn(n+1, x)
    x = brentq(g, 1.0, n + 2.0) #finds the first root of g(x)
            #in the interval (1, n+2). Needs g(1), g(n+2) to have opossite signs
    return x * np.sqrt(mu/rho) / (2*np.pi*R) #the frequency in Hz


def torsional_group(freqs, D, normals, n):
    """
    Calculates the torsional group of order n in freqs.

    Parameters
    ----------
    freqs: ndarray, shape (n_modes,)
        Elastic mode's frequencies in increasing order
    D: ndarray, shape (n_modes, n_points, 3)
        Displacment of each surface vertex for every mode 
    normals: ndarray, shape(n_points, 3)
        Outward unit normals at each surface vertex
    n: int
        Order of the torsional group

    Returns
    -------
    torsional[start:start+ 2*n+1]: ndarray(2*n+1, )
        The slice of "torsional" that contains the group of order n
    """
    #d(dot)n for every mode at every point
    #(D -> mode(k), points(p), coordinates(c)), (normals-> points(p), coordinates(c))
    #einsum sums over the axis of the missing letter (c).    
    in_out = np.einsum("kpc,pc->kp", D, normals)

    #numeratos -> (d(dot)n)^2 summed over points(axis=1) -> the in n out motion of every mode
    #denominator -> |d|^2 summed over points and coordinates(axis=(1,2)) -> the total motion of each mode
    #share is in 0, 1, with 0->pure sliding along the surface, 1-> pure in n out
    share = (in_out ** 2).sum(axis = 1) / (D**2).sum(axis = (1, 2))

    #indexing freqs with a boolean array, keeping only the torsional modes
    torsional = freqs[share < 0.01]

    #torsional modes come in groups of order n, containing 2*n+1 modes
    #So the group of order n starts at position (2*2+1)+(2*3+1)+...+(2*(n-1)+1) = 
    #2*((n-1)*(n)/2) + (n-2)*1 - (2*1) -(2*0) = n^2-4 
    start = n**2 - 4 

    #the slice containg the torsional modes of order n
    return torsional[start:start+ 2*n+1]


def convergence(shape="sphere.step", material="steel", maxhs=(0.1, 0.07, 0.05, 0.035), n_max=3, n_modes=30):
    """
    Table of the torsional modes of order n against Lamb's exact value for several meshes.

    Parameters
    ----------
    shape: str
        File name of the STEP file
    material: str
        The name of the material on the csv file
    maxhs: tuple
        maxh values to calculate
    n_max: int
        Max order of the torsional group
    n_modes: int
        Number of elastic modes to be kept
    """
    E, nu, rho, eta, mu, lam = load_material(material)
    solid, centre, size = load_geometry(shape)

    ns = range(2, n_max+1)
    f_exact = {n: lamb_torsional(n, mu, rho, size/2) for n in ns}

    rows = {n: [] for n in ns}      
    errors = {n: [] for n in ns}

    for i, maxh in enumerate(maxhs):

        mesh, _ = make_mesh(solid, maxh, size)
        fes, freqs, vecs, rigid = solve_modes(mesh, mu, lam, rho, n_modes, 6)
        points, tris, normals, areas, vertex_ids, D = extract_surface(mesh, fes, vecs)

        for n in ns:
            f = torsional_group(freqs, D, normals, n)
            if len(f) < 2*n+1: #slice of tortional modes of order n cat before it ended
                raise ValueError(f"found only {len(f)} torsional modes of order {n}, expected {2*n+1}. Increase n_modes")

            error = (f.mean() - f_exact[n]) / f_exact[n] #classic error, using the mean of the values in f
        
            if i>0:
                #compares the how much the error has shrinked with the previous mesh size.
                #Theory predicts around (maxh_previous - maxh_current)^2
                ratio = maxhs[i - 1] / maxh
                drop = errors[n][-1] / error  #how many times smaller the error got
                predicted = (ratio) ** 4  #theory (P2)-> error h^4, so drop = ratio^4
                order = np.log(drop) / np.log(ratio) #the order of the error shrinkage
                drop_text, predicted_text, order_text = f"{drop:.1f}", f"{predicted:.1f}", f"{order:.1f}"
            else:  #the first mesh has nothing to compare with
                drop_text = predicted_text = order_text = "-"
            
            errors[n].append(error)


            rows[n].append(f"| {n} | {maxh:.3f} | {fes.ndof} | {f.mean():.2f} | {f.max() - f.min():.2f} "
                        f"| {f_exact[n]:.2f} | {100 * error:.4f} % | {drop_text} | {predicted_text} | {order_text} |")

    display(Markdown(f"**{shape}, {material}, torsional modes of order 2 up to order {n_max}**\n\n"
                     "| n | maxh [m] | unknowns | FEM mean [Hz] | spread [Hz] | exact frequency (Lamb) "
                     "|error | error drop | predicted (h⁴) | order |\n"
                     "|---|---|---|---|---|---|---|---|---|---|\n"
                     + "\n".join(row for n in ns for row in rows[n])))