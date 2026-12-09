import numpy as np
from shapely import Polygon, affinity

from motion_planning.obstacle_sets import ObstacleSet2d
from motion_planning.utils import create_rectangle_geometry, create_rectangle_geometry_anchored


class BugTrap(ObstacleSet2d):
    def __init__(
        self,
        x_range: list[float] = [-10.0, 10.0],
        y_range: list[float] = [-10.0, 10.0],
        gap_width: float = 1.0,
        x_loc: float = 0.0,
        y_loc: float = 0.0,
        rot_angle: float = 0.0,
    ):
        assert gap_width > 0 and gap_width < 6

        obstacles = []

        boundary = Polygon(
            [
                (x_range[0], y_range[0]),
                (x_range[0], y_range[1]),
                (x_range[1], y_range[1]),
                (x_range[1], y_range[0]),
            ]
        )

        super().__init__(obstacles=obstacles, boundary=boundary)
        # TODO: Make Gap Width Configurable
        # TODO: THE GAP WITH CONFIGURATION IS NOT WORKING FIX THIS

        ox = x_loc
        oy = y_loc

        # Top & Bottom Walls
        self.obstacles.append(
            create_rectangle_geometry_anchored(
                x_loc=-3.0+ox, y_loc=3.5+oy, x_width=6, y_length=1
            )
        )

        self.obstacles.append(
            create_rectangle_geometry_anchored(
                x_loc=-3.0+ox, y_loc=-4.5+oy, x_width=6, y_length=1
            )
        )

        # Rear Wall
        self.obstacles.append(
            create_rectangle_geometry_anchored(
                x_loc=3.0+ox, y_loc=-4.5+oy, x_width=1.0, y_length=9
            )
        )

        # Front Trap Walls
        self.obstacles.append(
            create_rectangle_geometry_anchored(
                x_loc=-3.5+ox, y_loc=4.5+oy, x_width=0.5, y_length=-(3.5 + (1.0 - gap_width))
            )
        )

        self.obstacles.append(
            create_rectangle_geometry_anchored(
                x_loc=-3.5+ox, y_loc=-4.5+oy, x_width=0.5, y_length=3.5 + (1.0 - gap_width)
            )
        )

        # Inner Trap Walls
        self.obstacles.append(
            create_rectangle_geometry_anchored(
                x_loc=-3.5+ox, y_loc=-1.0+oy+(1.0 - gap_width), x_width=2.5, y_length=0.5
            )
        )

        self.obstacles.append(
            create_rectangle_geometry_anchored(
                x_loc=-3.5+ox, y_loc=0.5+oy+(-(1.0 - gap_width)), x_width=2.5, y_length=0.5
            )
        )

        # Rotate BugTrap About the Critical Point
        rotated_obstacles = []
        for obs in self.obstacles:
            rotated_obstacles.append(affinity.rotate(obs, rot_angle, use_radians=True, origin=(ox, oy)))
        self.obstacles = rotated_obstacles

        self.critical_points.append(np.array([ox, oy]))


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    obst_set = BugTrap()
    obst_set.draw(plt.gca())
    plt.show()

    obst_set = BugTrap(gap_width=1.0)
    obst_set.draw(plt.gca())
    plt.show()
