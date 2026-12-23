"""Where things are and how they move: the scene of a site, its stations and users, and the bodies that move through it.

    scene.py      load the radio scene of a site, every surface bound to an entry of the material library
    layout.py     base stations and the places where users may be (channels/<site>/layout_v<k>.yaml)
    users.py      where the device of a user sits on each class of carrier
    houses.py     the buildings that hold users: walls, floors, places inside
    bodies/       the shapes of people, bicycles and cars for the ray tracer
    world.py      load_world(): who is where at any time; still users, users on straight tracks, generated worlds
    generated.py  reader of generated worlds (NumPy only)
    agents.py     the bodies of a world as objects of a Sionna scene, posed at every instant
    gen/          makes generated worlds: people, cyclists and cars that touch neither each other nor the scene
    points.py     user points of a layout as link sets, probe sets and validation walks (needs a GPU)
    mesh.py       PLY files and the audit of their diffraction edges
    plot.py       plan view of a layout

A world answers five calls, whatever its kind:
    ue_ids()          ids of all users
    ue_state(t_ms)    (ids, positions [n, 3], velocities [n, 3], antenna orientations [n, 3]) of the users present
    pose(t_ms)        position, yaw, velocity and presence of the bodies
    agent_parts()     the bodies' meshes and materials, to be added to the scene
    describe()        what run.json records
Times are in milliseconds and may be fractions.
"""
