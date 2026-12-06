from functools import lru_cache
import numpy as np
import ngsolve as ng
from scipy.integrate import solve_ivp
import scipy.sparse as sp
from main import load_material, load_geometry, make_mesh, solve_modes, extract_surface, strike_force, modal_response
from convergence import lamb_torsional, torsional_group


N_MODES=30
N_RIGID=6

@lru_cache(maxsize=None)  #built once, used by every test
def sphere():
    E, nu, rho, eta, mu, lam = load_material("steel")
    solid, centre, size = load_geometry("sphere.step")
    #a coarse mesh is used since it delivers the points of the tests while taking a significant load out fo computations
    mesh, maxh = make_mesh(solid, 0.05, size)
    fes, freqs, vecs, rigid = solve_modes(mesh, mu, lam, rho, N_MODES, N_RIGID)
    return dict(mu=mu, lam=lam, rho=rho, eta=eta, centre=centre, size=size,
                mesh=mesh, fes=fes, freqs=freqs, vecs=vecs, rigid=rigid)


def test_rigid_mode():
    #a free solid has 6 rigid modes (3 shifts, 3 rotations), all with frequencies at 0 Hz.
    s=sphere()
    #tests that there are 6
    assert len(s["rigid"]) == 6
    #tests that the max reigid mode's frequency is far below the min elastic mode frequency
    #due to numerical methods the rigid mode's frequencies qill not be exactly 0
    assert s["rigid"].max() < 0.01*s["freqs"][0]
    #tests that freqs are indeed shorted in increasing order    
    assert np.all(np.diff(s["freqs"]) >= 0)


def test_material_scaling():
    s = sphere()
    stiffer = solve_modes(s["mesh"], 4*s["mu"], 4*s["lam"], s["rho"], N_MODES, N_RIGID)[1]
    denser = solve_modes(s["mesh"], s["mu"], s["lam"], 4*s["rho"], N_MODES, N_RIGID)[1]
    #μ->4μ, λ->4λ implies K->4K since stress σ relies on λ and μ and K relies on it. 
    #Since the modes satisfy Kd=(ω^2)Md, K->4K implies ω^2->4ω^2 => ω->2ω
    assert np.allclose(stiffer, 2 * s["freqs"], rtol=1e-5)
    #ρ->4ρ implies Μ->4Μ since M relies in it. 
    #Since the modes satisfy Kd=(ω^2)Md, M->4M implies ω^2->(1/4)ω^2 => ω->(1/2)ω
    assert np.allclose(denser, s["freqs"] / 2, rtol=1e-5)


def test_mass_orthogonal():
    s = sphere()
    #builds M exaclty like in soolve_modes
    u, v = s["fes"].TnT()
    mass = ng.BilinearForm(s["fes"])
    mass += s["rho"] * ng.InnerProduct(u, v) * ng.dx(bonus_intorder=2)
    mass.Assemble()
    M = sp.csr_matrix(mass.mat.CSR(), shape=(mass.mat.height, mass.mat.width), copy=True)

    #gram[i,j]=((d_i)^T)*M*(d_j). It needs to be 1 if i=j, 0 otherwise
    gram = s["vecs"].T @ (M @ s["vecs"])

    #tests if gram is indeed I
    assert np.allclose(gram, np.eye(N_MODES), atol=1e-10)


def test_lamb_torsional():
    s = sphere()
    points, tris, normals, areas, vertex_ids, D = extract_surface(s["mesh"], s["fes"], s["vecs"])
    R = np.linalg.norm(points - s["centre"], axis=1).mean() #the true radius, as in convergence
    group2 = torsional_group(s["freqs"], D, normals, 2) #torsional group of order 2
    group3 = torsional_group(s["freqs"], D, normals, 3) #torsional group of order 3
    assert len(group2) == 5
    assert len(group3) == 7
    error2 = (group2.mean() - lamb_torsional(2, s["mu"], s["rho"], R)) / lamb_torsional(2, s["mu"], s["rho"], R)
    error3 = (group3.mean() - lamb_torsional(3, s["mu"], s["rho"], R)) / lamb_torsional(3, s["mu"], s["rho"], R)    
    assert 0 < error2 < 0.02
    assert 0 < error3 < 0.03


def test_modal_response():
    #example parameters for the strike. f is the initialized frequency of a mode
    #b is also initialized since they is no strike to calculate it from
    f0, eta, b, tau, F0 = 440.0, 0.01, 0.7, 2e-3, 100.0
    fs, t, s, pulse_s, qdd, qdd_quad = modal_response(np.array([f0]), eta, np.array([b]), tau, F0, 0.02)
    w, zeta = 2 * np.pi * f0, eta / 2

    def force(time):
        #The half-sine pulse f(t): F0*sin(pi*t/tau) during the contact, 0 after it, as in strike_force
        if time <= tau:
            return F0 * np.sin(np.pi * time / tau)
        return 0.0

    def motion(time, y):
        #The oscillator (second order ODE) as two first order ODE 
        q, q_dot = y
        q_ddot = b * force(time) - 2 * zeta * w * q_dot - w**2 * q #the equation to be solved
        return [q_dot, q_ddot]

    #SciPy's ODE solver, returns q and q' 
    ode = solve_ivp(motion, (0, t[-1]), [0.0, 0.0], t_eval=t, max_step=tau/50, rtol=1e-10, atol=1e-14)

    #the force at every time sample
    forces = np.array([force(time) for time in t])
    #q'' calclulated from ode 
    qdd_ode = b * forces - 2 * zeta * w * ode.y[1] - w**2 * ode.y[0]

    #checks that the maximum allowed error is less than 10^(-4)
    assert np.abs(qdd[0] - qdd_ode).max() < 1e-4 * np.abs(qdd_ode).max()
   

