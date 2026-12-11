# Spaces

## Creating Your Own Space

There are a only a few required functions to implement a new `RobotSpace`. Implementing these functions will allow
use with most of the search algorithms.

```python
class CustomRobotSpace(RobotSpace):
    def __init__(self):
        RobotSpace.__init__(self)

        # Required Instance Variables
        self.angular_dims_start: int = 2
        self.edge_validity_delta: float = 200.0

        self.state_dims: int = 3
        self.c_space_lower_bound: np.ndarray = np.array([-10, -10, 0.0])
        self.c_space_upper_bound: np.ndarray = np.array([10, 10, 2*np.pi])

    def is_valid(self, state):
        # Required To Be Implemented
    
    def make_state(self, state: np.ndarray):
        # Required To Be Implemented
    
    def sample_point(self):
        # Required To Be Implemented
    
    def dist(self, state1, state2):
        # Required To Be Implemented

    def batch_is_valid(self, states: np.ndarray):
        # Optional (Can Speed Up Collision Detection if implemented)

    def draw_environment(self, ax):
        # Optional (Helps visualize robot environment)
    
    def draw_state(self, ax, state):
        # Option (Helps visualize robot state)
```

## Built-in Space Reference

This reference describes the spaces exported by `motion_planning.space`, plus
the experimental PyTorch approximation class. All lengths and positions use
the coordinate units of the selected workspace. Angles are in radians.

### Shared Concepts

#### States and Bounds

A state is a point in configuration space, not necessarily just a workspace
position. For example, a planar car state also contains its speed, steering
angle, and heading, while a fixed-base arm state contains its joint angles.
The `state_dims` attribute gives the number of scalar coordinates.

`c_space_lower_bound` and `c_space_upper_bound` are per-coordinate arrays used
by sampling and planning code. `angular_dims_start` identifies the first
angular coordinate for angular-aware interpolation; `None` means the state has
no angular suffix. Individual classes can use custom sampling ranges, so
consult the class entry instead of assuming bounds are identical everywhere.

#### Shared `RobotSpace` Interface

`RobotSpace` is the base contract for a planning space. A concrete subclass
normally implements:

- `make_state(state)`: wrap a numeric vector in the state type expected by the
    space.
- `sample_point()`: draw one configuration, without necessarily checking
    collision validity.
- `is_valid(state)`: return whether a configuration satisfies the space's
    collision and constraint rules.
- `dist(state1, state2)`: return the metric used by planners to compare states.
- `generate_robot_representation(state)`: create the geometry used to
    visualize or collision-check the robot.

`sample_valid_point()` repeatedly samples until `is_valid` succeeds. It has no
attempt limit, so use it only when the valid region has a meaningful chance of
being sampled.

`is_valid_edge(start, end)` interpolates between configurations using
`edge_validity_delta` and rejects the edge when an interpolated state is
invalid. A smaller delta samples more densely and usually costs more collision
checks. Batched edge checks are available through `batch_is_valid_edge` and
`batch_is_valid_edge_uniform`; their inputs are arrays shaped `(batch, state_dims)`.

`set_obstacles(obstacle_set)` installs an obstacle set and updates workspace
ranges from its boundary. In 2D, configuration bounds for the first two
position coordinates are updated when the class layout indicates those
coordinates are spatial. `RobotSpace3D` expects a 3D boundary represented as
`(center_x, center_y, center_z, size_x, size_y, size_z)`.

### Base Classes

#### `RobotSpace`

Base interface and shared 2D planning utilities. It initializes the collision
counter, default workspace ranges, edge interpolation spacing, and fields for
state dimensions and configuration-space bounds. It is not directly usable:
subclasses must supply their state, sampling, distance, validity, and robot
geometry behavior.

Constructor: `RobotSpace()`; it takes no arguments.

Important attributes:

- `obstacles`: installed obstacle geometries.
- `boundary`: workspace boundary geometry.
- `edge_validity_delta`: maximum interpolation spacing for edge checks.
- `state_dims`: number of values in a state.
- `c_space_lower_bound`, `c_space_upper_bound`: per-coordinate sampling
    limits.
- `angular_dims_start`: first angular coordinate, or `None`.
- `num_collision_checks`: collision-check counter, incremented by concrete
    validity implementations.

#### `RobotSpace3D`

Adds three-dimensional workspace ranges, obstacle-boundary handling, and
Rerun-based environment drawing. The constructor takes no arguments. A 3D
subclass still needs to initialize its configuration-space fields and provide
the robot-specific methods from `RobotSpace`.

`draw_environment(ax, method="rerun")` currently supports the `"rerun"`
renderer; the Matplotlib branch is not implemented. The `ax` parameter is
retained for API compatibility with 2D drawing methods and is not used by the
Rerun path.

#### `HolonomicRobot`

Base class for systems whose motion is not restricted by a control-driven
dynamics model. Its constructor takes no arguments. The default
`sample_task(task_type="random")` returns two independently sampled valid
states for `task_type="random"`; the `"structured"` option is not implemented.

#### `NonHolonomicRobot`

Base class for systems advanced through controls and discrete-time dynamics.
Its constructor takes no arguments and sets `dt=0.1`; concrete vehicles may
override this value. Subclasses implement `make_control`, `state_derivative`,
`sample_controls`, and `clip_state` in addition to the usual space operations.

`extend_state(state, time, controls=None, do_collision_checking=True)` applies
one control for `int(time / dt)` steps. When `controls` is omitted, one is
sampled. It returns `(last_state, controls, elapsed_time)`. If collision
checking is enabled, integration stops before appending the first invalid
state. Any duration remainder smaller than `dt` is discarded.

`simulate(starting_state, control_seq)` applies a sequence of
`(control, duration)` pairs with collision checking disabled and returns the
state at the start and after each control interval.

### Holonomic Robot Spaces

#### `PointRobot`

Point robot translating in a 2D workspace. Its state is `(x, y)`; the robot has
no footprint, and collision is checked at that point. Default coordinates are
sampled from `[-10, 10]` on each axis.

Constructor: `PointRobot(edge_validity_delta=0.5)`.

- `edge_validity_delta` (`float`): maximum spacing between interpolated states
    during edge collision checks. Lower values produce denser checks.

#### `DiscRobot`

Circular robot translating in 2D. Its state `(x, y)` gives the disk center;
the complete disk must stay within the workspace boundary and must not
intersect obstacles. Default center coordinates are sampled from `[-10, 10]`.

Constructor: `DiscRobot(edge_validity_delta=0.5, disc_radius=1.5)`.

- `edge_validity_delta` (`float`): maximum interpolation spacing for edge
    checks.
- `disc_radius` (`float`): disk radius in workspace units.

#### `PolygonalRobot`

Rectangular mobile robot with state `(x, y, theta)`. The rectangle is centered
at `(x, y)` and rotated by `theta`; the default validity check requires the
whole rectangle to lie within the workspace boundary. Heading is sampled from
`[0, 2*pi]`.

Constructor:
`PolygonalRobot(edge_validity_delta=0.5, robot_width=0.5, robot_length=3)`.

- `edge_validity_delta` (`float`): maximum interpolation spacing for edge
    checks.
- `robot_width` (`float`): rectangle width along its local x-axis.
- `robot_length` (`float`): rectangle length along its local y-axis before
    rotation.

The dimensions are in workspace units; `theta` is in radians.

#### `FixedArm`

Planar fixed-base serial arm rooted at the workspace origin. The state has one
relative joint angle per link; the first link angle is measured from the world
x-axis and each later angle is relative to the previous link. Link lengths are
fixed, and nonadjacent links are checked for self-collision.

Constructor: `FixedArm(egde_validity_delta=0.5, arm_link_lengths=np.array([2, 2]))`.

- `egde_validity_delta` (`float`): edge interpolation spacing. The misspelling
    is part of the current constructor API; the value is stored as
    `edge_validity_delta`.
- `arm_link_lengths` (`numpy.ndarray`): link lengths in workspace units. The
    array length determines the number of links and state dimensions. The
    default is two links of length 2.

Each joint angle is sampled over `[0, 2*pi]` radians.

#### `PlanarMobileArm`

Planar mobile base carrying a serial arm. The state is `(x, y, theta_0, ...,
theta_{n-1})`: base position followed by one angle per link. The first angle is
sampled from `[0, pi]`, and subsequent angles from `[0, 2*pi]`.

Constructor:
`PlanarMobileArm(edge_validity_delta=0.5, base_width=2, base_length=0.1, num_links=3, arm_lengths=None)`.

- `edge_validity_delta` (`float`): maximum interpolation spacing for edge
    checks.
- `base_width` (`float`): mobile base width in workspace units.
- `base_length` (`float`): mobile base length in workspace units.
- `num_links` (`int`): number of arm links; must be positive.
- `arm_lengths` (`list[int]` or `None`): link lengths. If omitted, each link
    has length 1. If supplied, the list length must equal `num_links`.

The state dimension is `2 + num_links`. Joint angles are in radians.

#### `SphereRobot`

Spherical robot in a 3D workspace, with state `(x, y, z)` giving its center.
Each coordinate is sampled from `[-10, 10]`; the default `robot_radius` is
`0.5` and `edge_validity_delta` is `0.1`. The constructor takes no arguments.

This class is incomplete: `is_valid` raises `NotImplementedError`, so it
cannot currently perform planning that relies on collision checking. The
`r` argument of `generate_robot_representation(state, r)` specifies the radius
for the returned surface representation; it does not default to
`robot_radius`.

#### `UR5`

Partial 3D configuration-space and visualization model for a UR5-style arm.
The constructor takes no arguments. The current state contains four joint
angles, `(theta_0, theta_1, theta_2, theta_3)`, each sampled over
`[0, 2*pi]` radians. `edge_validity_delta` defaults to `0.1`.

This is not a complete physical UR5 model: the current state has four values,
and `is_valid` is unimplemented. Do not assume its state dimensions or limits
match a particular physical robot configuration.

### Nonholonomic Robot Spaces

#### `DubinsCar`

Car-like robot with state `(x, y, v, phi, theta)`: position, signed speed,
steering angle, and heading. The sampled ranges are `x,y in [-10, 10]`,
`v in [-3, 3]`, `phi in [-pi/3, pi/3]`, and `theta in [0, 2*pi]`.

Constructor:
`DubinsCar(edge_validity_delta=0.05, car_width=2.0, car_length=4.0)`.

- `edge_validity_delta` (`float`): maximum interpolation spacing used for
    edge collision checks.
- `car_width` (`float`): vehicle footprint width in workspace units.
- `car_length` (`float`): vehicle footprint length; also used as the wheelbase
    in the heading-rate equation.

Controls are `(a, psi)`: longitudinal acceleration and steering-angle rate.
The default random-control ranges are `a in [-5, 5]` and `psi in [-1, 1]`;
integration uses `dt=0.05`. All angles are radians.

#### `SkidSteerCar`

Planar vehicle with state `(x, y, theta)`, where heading is in radians and
position is in workspace units. The default footprint is width 1 and length 2;
the constructor currently exposes only the edge interpolation spacing.

Constructor: `SkidSteerCar(edge_validity_delta=0.05)`.

- `edge_validity_delta` (`float`): maximum interpolation spacing used for
    edge collision checks.

Controls are `(v, delta)`: signed translational speed and angular rate, sampled
from `[-3, 3]` and `[-pi, pi]`, respectively. `sample_controls(bias=0.5)` uses
`bias` as the probability of selecting translation; otherwise it selects
rotation in place. The default integration step is `dt=0.1`.

### Approximation Spaces

Approximation spaces wrap another space. Configure that wrapped space,
including its obstacles, before constructing the approximation because the
obstacle primitive representation is computed during initialization.

#### `ApproximationSpace`

2D circle-based approximation for batched collision checks. It delegates
state creation, sampling, and distance to the wrapped space, and reuses its
state dimension and configuration bounds.

Constructor:
`ApproximationSpace(space, batch_size=1000, do_overapproximation=False)`.

- `space` (`RobotSpace`): configured 2D space to wrap. It must provide
    polygon obstacles and batched robot representations containing rectangles,
    segments, and points.
- `batch_size` (`int`): maximum number of states evaluated in a collision
    batch.
- `do_overapproximation` (`bool`): when true, supported circle radii are
    inflated by `sqrt(2)`. This is more conservative and may classify some
    collision-free configurations as invalid.

#### `ApproximationSpace3D`

Experimental approximation adapter for a 3D space. Its expected input includes
3D obstacle arrays and batched prism, cylinder, and point robot
representations.

Constructor:
`ApproximationSpace3D(space, batch_size=1000, do_overapproximation=False)`.

- `space` (`RobotSpace3D`): configured 3D space to wrap.
- `batch_size` (`int`): intended batch size for collision processing.
- `do_overapproximation` (`bool`): requests conservative inflation where
    implemented.

This implementation is incomplete: 3D obstacle conversion and some primitive
conversion paths are marked as work in progress. Validate results against the
wrapped space before relying on this adapter.

#### `ApproximationSpaceTorch`

Experimental PyTorch implementation of the 2D circle approximation. This class
is available from its module but is not included in the package-level
`motion_planning.space` exports.

Constructor:
`ApproximationSpaceTorch(space, batch_size=1000, do_overapproximation=False, device='cpu')`.

- `space` (`RobotSpace`): configured 2D space to wrap, with polygon obstacles
    and batched rectangle, segment, and point representations.
- `batch_size` (`int`): number of states evaluated in one collision batch.
- `do_overapproximation` (`bool`): inflate supported circle radii by
    `sqrt(2)` for more conservative checks.
- `device` (`str` or `torch.device`): device for PyTorch calculations, such as
    `'cpu'` or `'cuda'`.

The module prints a testing warning and has incomplete primitive handling.
Verify results against the wrapped space before using it for planning.