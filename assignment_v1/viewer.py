import numpy as np
import ngsolve as ng
from ngsolve.webgui import Draw
import k3d
import ipywidgets as widgets
from IPython.display import display, Audio
from scipy.integrate import cumulative_trapezoid
import matplotlib.pyplot as plt
from main import strike_again

#settings for the webgui
look = {                              
    "Colormap": {"ncolors": 64}, # smooth gradient
    "Objects": {"Wireframe": True, "Edges": False, "Axes": False},  #no weird initial lines
    "subdivision": 3,  # smoother curved surfaces
    "Multidim": {"speed": 6} #speed of animation
}

#settings for the k3d
NGSOLVE_COLOURS = [0.00, 0.0, 0.0, 1.0,
                   0.25, 0.0, 1.0, 1.0,
                   0.50, 0.0, 1.0, 0.0,
                   0.75, 1.0, 1.0, 0.0,
                   1.00, 1.0, 0.0, 0.0]

BACKGROUND = 0x2B2D31


#experiment with the strike vector
def strike_markers(res):
    """webgui object for the strike: a dot at the struck vertex and a line along the strike directions"""
    hit = res.points[res.i]
    arrow_start = hit - 0.2 * res.size * res.d
    strike_dot = {"type": "points", "position": list(hit), "size": 15,
                  "color": "black", "name": "strike point"}
    strike_line = {"type": "lines", "position": list(arrow_start) + list(hit),
                   "color": "black", "name": "strike direction"}
    return [strike_dot, strike_line]

#the strike
def show_strike(res):
    """Show the strike point and direction."""    
    Draw(res.density, res.mesh, settings=look, objects=strike_markers(res))

#The graph looked jagged because the 44100 per seconnd sampling poitns were too little for the first 10 periods
#of the lowest mode: about 10/5000 = 2 ms in total. Now it uses a new q for the specified time frame.
#damping_boost added for animation purposes
def q_probe(res, times, damping_boost=1.0):
    """Modal amplitudes q_k(t) at arbitrary times, shape (n_modes, len(times)), via Duhamel's integral."""    
    s = np.linspace(0.0, res.tau, 400)
    pulse_s = res.F0 * np.sin(np.pi * s / res.tau)         
    freqs, b = res.freqs, res.b
    zeta = res.eta / 2 
    w = 2 * np.pi * freqs   


    z = min(zeta * damping_boost, 0.9) #damping boosted. The min in case zeta*damping goes above 1 
    wd_b = w * np.sqrt(1 - z**2) #new w_d
    lamda_b = -z * w + 1j * wd_b #new lamda
    
    q_out = np.zeros((len(freqs), len(times)))
    
    for k in range(len(freqs)):
        S_tau = cumulative_trapezoid(pulse_s * np.exp(-lamda_b[k] * s), s, initial=0)
        S = np.interp(times, s, S_tau.real) + 1j * np.interp(times, s, S_tau.imag)
        E = np.exp(lamda_b[k] * times) * S 
        q_out[k]   = b[k] / wd_b[k] * E.imag 
    return q_out


def probe_plot(res, periods = 10):
    """
    Plot the displacement of the strike point along the strike direction over time.

    Parameters
    ----------
    res: SimpleNamespace
        Result of case(...)
    periods: float
        Length of the plot in periods of the lowest mode
    """    
    t_fine = np.linspace(0, periods / res.freqs[0], 4000)     #4000 sampling points in the 'periods' periods time
    q_out = q_probe(res, t_fine)

    #motion of the strike point along the strike direction, all modes together
    probe_modes = res.D[:, res.i, :] @ res.d      #how much each mode moves the strike point along d
    u_probe = probe_modes @ q_out    #sum over modes of probe_modes[k] * q_out[k]
    
    fig, ax = plt.subplots(figsize=(11, 3))
    ax.plot(t_fine * 1e3, u_probe * 1e6, lw=0.8)
    ax.set(xlabel="t [ms]", ylabel="displacement [μm]",
        title="motion at the strike point")
    fig.tight_layout()
    plt.show()


#animation of mode k
def animate_mode(res, k, exaggeration=0.1, n_frames=40):
    """Animate mode k with the NGSolve webgui (one oscillation, no damping)."""    
    D, vecs, fes, mesh, size = res.D, res.vecs, res.fes, res.mesh, res.size    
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

#damping boost for animation_full and show_motion

def damping_boost_for(res, fade, duration):
    """Damping multiplier making the lowest mode's amplitude fall to 'fade' within 'duration' (1 if fade is None)."""    
    if fade is None:
        return 1.0                                       
    zeta, w0 = res.eta / 2, 2 * np.pi * res.freqs[0]
    damping_boost = np.log(1 / fade) / (zeta * w0 * duration) #The modes fade on a factor of e^(-ζωt) wothout the damping boost
            #e^(-(db)*ζωt) with it. fade --> target amplitude of the motion after the "duration". Solving the equatio
            #e^(-(db)*ζωt) = fade gives the target damping boost
    return(damping_boost)

#the full movement

def animation_full(res, duration = 2e-3, n_frames = 60, exaggeration = 0.05, fade=None):
    """Animate the motion after the strike with the NGSolve webgui."""    
    vecs, fes, mesh, size = res.vecs, res.fes, res.mesh, res.size    
    times = np.linspace(0, duration, n_frames)  #same idea as the refined graph for the use of q_probe
    damping_boost = damping_boost_for(res, fade, duration) #the damping boost (if any)
    U = vecs @ q_probe(res, times, damping_boost)
    scale = exaggeration * size / np.abs(U).max() #largest single displacement value, over all unknowns and frames

    frames = ng.GridFunction(fes, multidim=0)
    frame = ng.GridFunction(fes)

    for j in range (n_frames):
        frame.vec.FV().NumPy()[:] = U[:, j] * scale  
        frames.AddMultiDimComponent(frame.vec)

    Draw(frames, mesh, deformation=True, animate=True, interpolate_multidim=True,
        autoscale=False, min=0, max=exaggeration * size, settings=look, objects=strike_markers(res))  


"""note experiment"""

def note_name(f):
    """Nearest musical note to frequency f, with the offset in cents."""
    NOTES = ["C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B"]
    n = 12 * np.log2(f / 440.0)  #distance from A4 as semitones
    nearest = int(np.round(n))   #rounds the distance
    cents = int(np.round(100 * (n - nearest)))  #calcluating how far n is from nearest in cents
    key = 69 + nearest     #using MIDI numbering (A4 --> number 69)
    return f"{NOTES[key % 12]}{key // 12 - 1} {cents:+d} cents" #key// 12 -1 is the octave


"""k3d experiments"""

def surface(res):
    """Surface points (float32), triangles and size, in the types k3d needs."""    
    points = res.points.astype(np.float32)  #transformed to float32 for k3d
    triangles = res.tris.astype(np.uint32)  #same
    size = float(res.size)   #size of the plot
    return points, triangles, size

def lengths(u):
    """Length of each displacement vector along the last axis, as float32."""    
    return np.linalg.norm(u, axis=-1).astype(np.float32)


#The eignvectors have arbitary sizes and their size means nothing visually
#Calculates with "lengths" every displacment at every point and scales 
#the whole mode by it.
def unit_mode(res, k):
    """Surface displacements of mode k scaled so the largest has length 1."""    
    d = res.D[k]
    return d / lengths(d).max()


#k3d's animation format as dicts
def frames_of(points, motions, seconds, scale):
    """k3d time dicts {time: vertices} and {time: colours} for motions of shape (n_frames, n_points, 3)."""    
    n_frames = len(motions)
    vertices, colours = {}, {}
    for frame in range(n_frames):
        motion = motions[frame]  #this frame's displacements
        time = frame / n_frames * seconds   #when this frame is shown
        key = str(time)     #k3d wants the times as strings
        vertices[key] = (points + scale * motion).astype(np.float32) #displacments
        colours[key] = lengths(motion) #colors
    return vertices, colours

def picture(points, triangles, vertices, colour):
    """k3d plot with the coloured surface and its wireframe. Returns the plot and both objects."""    
    
    plot = k3d.plot(grid_visible=False, axes_helper=0, background_color=BACKGROUND,
                    menu_visibility=False, height=500)  #the plot background and controls
    #the coloured surface, the main object of every frame. 
    surface_mesh = k3d.mesh(vertices, triangles, attribute=colour,
                            color_map=NGSOLVE_COLOURS, color_range=[0, 1],
                            flat_shading=False) 
    #the wireframe (meshlines)
    mesh_lines = k3d.mesh(vertices, triangles, wireframe=True,
                          color=0x000000)  #the mesh lines
    plot += surface_mesh  #surface added to the plot
    plot += mesh_lines  #mesh lines added to the plot
    return plot, surface_mesh, mesh_lines

def side_by_side(plot, controls):
    """Display the controls (left, 30 %) next to the plot (right, 70 %)."""    
    picture_box = widgets.Output(layout=widgets.Layout(width="70%", overflow="hidden"))
    #everything displayed within this block lands inside the box instead of the normal cell's output.
    with picture_box: 
        display(plot)
    #VBox stacks widgets vertically, controls will contain the widgets    
    column = widgets.VBox(controls, layout=widgets.Layout(width="30%", padding="0 10px 0 0"))
    #HBox stacks widgets horizontically
    display(widgets.HBox([column, picture_box]))

def deformation_slider(value):
    """Slider for the exaggeration, starting at 'value'."""    
    return widgets.FloatSlider(value=value, min=0.0, max=0.5, step=0.01,
                               description="deformation", continuous_update=False,
                               layout=widgets.Layout(width="95%"))


def mode_controls(res, start=0):
    """Mode dropdown with ◀/▶ buttons. Returns the dropdown and the laid out block."""    
    labels = [f"{k}: {f:.1f} Hz  {note_name(f)}" for k, f in enumerate(res.freqs)] #labels on the dropdown menu
    n_modes = len(labels)
    #dropdown menu
    pick = widgets.Dropdown(options=list(zip(labels, range(n_modes))), description="mode",
                            value=start, layout=widgets.Layout(width="95%"))  #the dropdown menu

    small = widgets.Layout(width="auto") 
    #the buttons
    previous = widgets.Button(description="◀ previous", layout=small)
    following = widgets.Button(description="next ▶", layout=small)

    #the functions of the buttons
    def go_previous(button):
        pick.value = (pick.value - 1) % n_modes
    def go_next(button):
        pick.value = (pick.value + 1) % n_modes
    
    #matching the buttons with the functions
    previous.on_click(go_previous)
    following.on_click(go_next)

    return pick, widgets.VBox([pick, widgets.HBox([previous, following])])


def player(plot):
    """Play, pause, restart and speed controls for a k3d animation."""    
    small = widgets.Layout(width="auto")
    #the buttons
    play = widgets.Button(description="▶ play", layout=small)   #the buttons
    pause = widgets.Button(description="⏸ pause", layout=small)
    restart = widgets.Button(description="⏮ restart", layout=small)
    #the animation speed slider
    speed = widgets.FloatSlider(value=1.0, min=0.1, max=3.0, step=0.1,
                                description="speed", continuous_update=False,
                                layout=widgets.Layout(width="95%"))
   
    #the functions of the buttons
    def start(button): 
        plot.start_auto_play()

    def stop(button):
        plot.stop_auto_play()

    def back_to_start(button):
        plot.stop_auto_play()
        plot.time = 1e-6  #The only way i have found to make this actually work 
        plot.time = 0.0
        plot.start_auto_play()

    #the slider's function
    def set_speed(change):
        plot.time_speed = change["new"]

    #matching widget to functions
    play.on_click(start)
    pause.on_click(stop)
    restart.on_click(back_to_start)
    speed.observe(set_speed, "value")
    return widgets.VBox([widgets.HBox([play, pause, restart]), speed])

def k3d_strike(res):
    """k3d objects for the strike, a dot at the struck vertex and a line along the strike direction."""
    #the strike arrow
    hit = res.points[res.i]
    start = hit - 0.2 * res.size * res.d  #same arrow as the webgui one
    dot = k3d.points(positions=hit[None].astype(np.float32),
                     point_size=0.03 * res.size, color=0x000000)
    line = k3d.line(np.array([start, hit], dtype=np.float32),
                    color=0xEF9F76, width=0.005 * res.size, shader="mesh")
    return [dot, line]

def mode_view(res, moving, n_frames=32, exaggeration=0.1, start=0):
    """The k3d mode browser. moving=False shows still shapes (thumbnails), moving=True shows the animated ones."""    
    #here the whole "mode browser" is built
    #moving = False gives a still pickture (as a thumbnail)
    #moving = True gives the animation
    points, triangles, size = surface(res) #the surface points, triangles and plot size
    swing = np.cos(2 * np.pi * np.arange(n_frames) / n_frames) #one full oscillations for n_frames
    deform = deformation_slider(exaggeration) #the exaggeration slider

    def shapes(k):
        #shape of mode k as k3d wants it
        d = unit_mode(res, k) #mode k with its largest displacment = 1
        scale = deform.value * size #reads the slider's value every redraw
        if moving:
            return frames_of(points, swing[:, None, None] * d[None], 1.0, scale) 
        return (points + scale * d).astype(np.float32), lengths(d)

    pick, mode_bar = mode_controls(res, start) 
    #inside this functions instead of a seperate helper as it needs things that only exist inside mode_view.
    #Could be a seperate helper for a better formating of the code but there is no other reason.
    info = widgets.Output()

    def show_info():
        info.clear_output() #remove the previous mode's text 
        with info:
            print(describe_mode(res, pick.value))

    show_info() #the text for the first mode
    plot, surface_mesh, mesh_lines = picture(points, triangles, *shapes(pick.value)) #the * unpacs the the 2 dicts returned
                                                                                       #by shapes(...)
    #inside this functions instead of a seperate helper as it needs things that only exist inside mode_view.
    #Could be a seperate helper for a better formating of the code but there is no other reason.
    hear = widgets.Button(description="▶ hear this mode", layout=widgets.Layout(width="auto"))
    sound_box = widgets.Output()

    def play_mode(button):
        loudest = np.abs(res.pressure).max() 
        p = abs(res.W[pick.value]) * res.qdd[pick.value]      
        sound_box.clear_output()
        with sound_box:
            display(Audio(p / max(loudest, np.abs(p).max()), rate=res.fs,
                          normalize=False, autoplay=True))

    hear.on_click(play_mode)

    #reactiong to changes
    def redraw(change=None):
        vertices, colour = shapes(pick.value)
        surface_mesh.vertices, surface_mesh.attribute = vertices, colour
        mesh_lines.vertices = vertices

    def update(change=None):
        redraw()
        show_info()
        sound_box.clear_output()

    pick.observe(update, "value")
    deform.observe(redraw, "value")
    #every control that is displayed
    controls = [mode_bar] + ([player(plot)] if moving else []) + [deform, info, hear, sound_box]
    side_by_side(plot, controls)

def mode_shape(res, exaggeration=0.1, start=0):
    """Mode browser: still mode shapes (thumbnails), with dropdown, ◀/▶, info text and sound."""    
    #The tunmbnail (moving = False)
    mode_view(res, moving=False, exaggeration=exaggeration, start=start)

def mode_oscillating(res, n_frames=32, exaggeration=0.1, start=0):
    """Mode browser: animated mode shapes with player, dropdown, info text and sound."""    
    #The animation (moving = True)
    mode_view(res, moving=True, n_frames=n_frames, exaggeration=exaggeration, start=start)

def describe_mode(res, k):
    """Text describing mode k, note, damping, excitation by the strike, radiation, share of the sound."""    
    f, zeta= res.freqs[k], res.eta/ 2 
    #the time for the amplitude to drop down to 1%
    ring_time = np.log(100) / (zeta * 2 * np.pi * f)
    #how hard the strike excites the mode relatie to the most excited mode
    excited = np.abs(res.b[k]) / np.abs(res.b).max()    
    #radiation weight relative to the best radiating mode
    radiation = abs(res.W[k]) / np.abs(res.W).max()
    #how loud the mode in in the sound relative to the loudest mode
    peaks = np.abs(res.W) * np.maximum(res.qdd.max(axis=1), -res.qdd.min(axis=1))  
    in_sound = peaks[k] / peaks.max()

    #text displayed on screen 
    text = (f"mode {k}: {f:.1f} Hz ≈ {note_name(f)}\n"
            f"ζ = {zeta:.1e}, rings {ring_time:.2f} s to 1 %\n"
            f"excited:   {100 * excited:.1f} %\n"
            f"radiates:  {100 * radiation:.1f} %\n"
            f"in sound:  {100 * in_sound:.1f} %")

    if excited < 0.01:
        text += "\n(barely excited: the strike is near a nodal line of this mode)"
    if radiation < 0.01:
        text += "\n(radiates poorly to this microphone)"
    if f > res.f_ok:
        text += f"\n(above the resolution limit {res.f_ok:.0f} Hz: shape and frequency approximate)"
    return text

def animate(res, t, u, exaggeration=0.1, seconds=4.0, label="after the strike", markers=False):
    """Play a surface motion u, shape (n_frames, n_points, 3) as a k3d animation with player and slider."""    
    points, triangles, size = surface(res)
    u = u / lengths(u).max()
    deform = deformation_slider(exaggeration)
    #frames of build the k3d's time dicts
    plot, surface_mesh, mesh_lines = picture(points, triangles,
                                             *frames_of(points, u, seconds, exaggeration * size))
    #the strike markers (optional)
    if markers:
        for obj in k3d_strike(res):
            plot += obj

    #redrawing if the slider moves
    def redraw(change):
        vertices, colour = frames_of(points, u, seconds, change["new"] * size)
        surface_mesh.vertices = vertices
        mesh_lines.vertices = vertices

    deform.observe(redraw, "value")
    #text displayed on screen
    times = widgets.Label(value=f"{1e3 * t[0]:.3f} … {1e3 * t[-1]:.3f} ms {label}")
    #player(plot) buildes the play, pause, restart and speed slider widgets
    side_by_side(plot, [player(plot), deform, times])


def motion_animated(res, t_window, n_frames=60, fade=None, exaggeration=0.1,
                    seconds=4.0):
    """Animate the motion after the strike with k3d over t_window = (start, end),
    displayed over 'seconds' seconds."""                    
    #computes the real motion of the surface after the strike

    #N0frames evenly spaced across the window
    t = np.linspace(t_window[0], t_window[1], n_frames)

    #damping boost
    boost = damping_boost_for(res, fade, t_window[1] - t_window[0])

    #every mode's amplitedu at each time
    q = q_probe(res, t, boost) #(n_modes, n_frames)
    
    #The modal superposition, the sum of d_k*(q_k)(t)
    u = np.einsum("kpc,kt->tpc", res.D, q)  
    animate(res, t, u, exaggeration, seconds, markers=True)    


"""viewer option"""


def show_mode(res, k=0, exaggeration=0.1, n_frames=32, viewer=None):
    """Animate mode k of the solid"""
    viewer = viewer or res.viewer  #use the viewer chosen on case, except if explicitly asked for a viewer
    if viewer == "k3d":
        mode_oscillating(res, n_frames=n_frames, exaggeration=exaggeration, start=k)
    else:
        animate_mode(res, k, exaggeration=exaggeration, n_frames=n_frames)


def show_motion(res, duration=2e-3, n_frames=60, exaggeration=0.05, fade=None, viewer=None):
    """Animate the real motion of the solid after the strike, all modes together"""
    viewer = viewer or res.viewer
    if viewer == "k3d":
        motion_animated(res, (0, duration), n_frames=n_frames, exaggeration=exaggeration, fade=fade)
    else:
        animation_full(res, duration=duration, n_frames=n_frames, exaggeration=exaggeration, fade=fade)



"""Strike picker widget"""


def pick_strike(res, duration=2e-3, n_frames=60, exaggeration=0.05, fade=None, seconds=4.0):
    """
    Click on the solid to strike it there and hear the result.
    """
    points, triangles, size = surface(res)
    at_rest = np.zeros(len(points), dtype=np.float32) #the colour of a solid at rest    
    plot, solid_mesh, wire_mesh = picture(points, triangles, points, at_rest)
    dot, lines = k3d_strike(res) #the original strike
    plot += dot
    plot += lines

    picking = widgets.ToggleButton(value=True, description="pick", layout=widgets.Layout(width="auto")) #the pick, view toggle
    motion = widgets.Button(description="▶ show motion", layout=widgets.Layout(width="auto")) #the "show animation" button   
    sound_box = widgets.Output() #the soundbox
    latest = res 

    def set_mode(change):
        if change["new"]: #True when pressed, False when not
            plot.mode = "callback"
        else:
            plot.mode = "view"

    picking.observe(set_mode, "value") #observes if the pick button is pressed
    plot.mode = "callback" #the button starts pressed

    def still():
        #stops the animation and puts the solid back on its original state
        plot.stop_auto_play()
        solid_mesh.vertices = points
        wire_mesh.vertices = points
        solid_mesh.attribute = at_rest #no colours -> back to plain green

    def on_click(params): #what happens on click
        nonlocal latest
        still()
        latest = strike_again(res, strike_point=params["position"]) #the new strike at the clicked point

        new_dot, new_lines = k3d_strike(latest) #new stike dot and lines
        dot.positions = new_dot.positions
        lines.vertices = new_lines.vertices

        sound_box.clear_output() #clears the old soundbox output
        with sound_box: 
            display((Audio(latest.pressure, rate=latest.fs, autoplay=True))) #new sound_box output

    def show_motion(button):
        t = np.linspace(0, duration, n_frames)
        boost = damping_boost_for(latest, fade, duration)
        u = np.einsum("kpc,kt->tpc", latest.D, q_probe(latest, t, boost))   #surface motion, every frame
        u = u / lengths(u).max()
        vertices, colours = frames_of(points, u, seconds, exaggeration * size)
        solid_mesh.vertices = vertices #a dict {time: vertices}: k3d animates it
        solid_mesh.attribute = colours #a dict {time: colours}: the colours move with the frames
        wire_mesh.vertices = vertices
        plot.time = 0.0
        plot.start_auto_play()

    solid_mesh.click_callback = on_click #when solid_mesh is clicked, call on_click
    motion.on_click(show_motion)
    side_by_side(plot, [picking, motion, player(plot), sound_box])