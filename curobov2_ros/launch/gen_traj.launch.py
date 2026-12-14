from launch import LaunchDescription
from launch.actions import ExecuteProcess, LogInfo, OpaqueFunction
from launch_ros.actions import Node
from launch.actions import IncludeLaunchDescription, DeclareLaunchArgument
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.parameter_descriptions import ParameterValue
from launch.conditions import IfCondition
from ament_index_python.packages import get_package_share_directory
import ast
import os
import sys
import yaml


def _resolve_path(path, base_dir):
    """Resolve package://, absolute, or relative-to-base_dir paths."""
    if not path:
        return path
    if path.startswith('package://'):
        rest = path[len('package://'):]
        package, _, tail = rest.partition('/')
        return os.path.join(get_package_share_directory(package), tail)
    if os.path.isabs(path):
        return path
    candidate = os.path.normpath(os.path.join(base_dir, path))
    return candidate if os.path.exists(candidate) else path


def load_descriptor(name_or_path):
    """Load robots/<name>.yaml without the removed Python server package."""
    path = name_or_path if os.path.isfile(name_or_path) else os.path.join(
        get_package_share_directory('curobov2_ros'), 'robots', f'{name_or_path}.yaml')
    with open(path, 'r') as file:
        desc = yaml.safe_load(file) or {}
    return {
        'base_link': desc.get('base_link'),
        'strategy_params': desc.get('strategy_params') or {},
        'curobo_config_path': _resolve_path(
            desc.get('curobo_config', ''), os.path.dirname(path)),
    }


def get_urdf_path_from_config(config_file_path, default_urdf_path):
    """
    Read urdf_path from the cuRobo robot config YAML.
    Falls back to default_urdf_path if the file or the key is missing.
    """
    try:
        with open(config_file_path, 'r') as file:
            config = yaml.safe_load(file)
            urdf_path = config.get('robot_cfg', {}).get('kinematics', {}).get('urdf_path')
            if urdf_path:
                return _resolve_path(urdf_path, os.path.dirname(config_file_path))
    except (FileNotFoundError, yaml.YAMLError, KeyError, AttributeError) as e:
        print(f"Warning: Could not load urdf_path from config file: {e}")
        print(f"Using default urdf_path: {default_urdf_path}")

    return default_urdf_path


def get_base_link_from_config(config_file_path, default_base_link):
    """
    Read base_link from the cuRobo robot config YAML.
    Falls back to default_base_link if the file or the key is missing.
    """
    try:
        with open(config_file_path, 'r') as file:
            config = yaml.safe_load(file)
            base_link = config.get('robot_cfg', {}).get('kinematics', {}).get('base_link')
            if base_link:
                return base_link
    except (FileNotFoundError, yaml.YAMLError, KeyError, AttributeError) as e:
        print(f"Warning: Could not load base_link from config file: {e}")
        print(f"Using default base_link: {default_base_link}")

    return default_base_link


def get_default_pose_from_config(config_file_path):
    """
    Read the robot's default (home) joint position from the cuRobo robot config
    YAML (kinematics.cspace.default_joint_position + joint_names). Returns
    (joint_names, positions) or (None, None) when the config does not carry one.
    """
    try:
        with open(config_file_path, 'r') as file:
            config = yaml.safe_load(file)
            cspace = config.get('robot_cfg', {}).get('kinematics', {}).get('cspace', {})
            names = cspace.get('joint_names')
            home = cspace.get('default_joint_position')
            if names and home and len(names) == len(home):
                return list(names), list(home)
    except (FileNotFoundError, yaml.YAMLError, KeyError, AttributeError, TypeError) as e:
        print(f"Warning: Could not load default pose from config file: {e}")

    return None, None


# Seeds RViz with the robot's configured home pose. Runs as a standalone process
# (transient_local / latched) so joint_state_publisher — and anyone else sourcing
# the descriptor's feedback topic — gets the default pose whenever it subscribes,
# instead of the all-zero / joint-limit-violating pose that JSP publishes for a
# topic with no messages yet. Republished for ~10 s so late subscribers get it,
# then only stays alive to keep the latched sample reachable; real
# emulator/driver states on the same topic supersede it afterwards.
_HOME_POSE_PUBLISHER_SRC = r'''
import sys
import time
import yaml
import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import JointState

config_path, topic = sys.argv[1], sys.argv[2]
cfg = yaml.safe_load(open(config_path))
cspace = cfg.get('robot_cfg', cfg).get('kinematics', {}).get('cspace', {})
names = cspace.get('joint_names')
home = cspace.get('default_joint_position')
if not names or not home or len(names) != len(home):
    print(f'[home_pose_publisher] no default_joint_position in {config_path}; '
          f'nothing to publish', flush=True)
    sys.exit(0)

rclpy.init()
node = rclpy.create_node('home_pose_publisher')
qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
pub = node.create_publisher(JointState, topic, qos)
msg = JointState()
msg.header.frame_id = ''
msg.name = list(names)
msg.position = [float(v) for v in home]
msg.velocity = []
msg.effort = []
# Keep publishing for ~10 s: joint_state_publisher uses a volatile
# subscription and may start after the first sample, which would leave the
# robot at zeros.
for _ in range(100):
    msg.header.stamp = node.get_clock().now().to_msg()
    pub.publish(msg)
    time.sleep(0.1)
print(f'[home_pose_publisher] published default pose on {topic}', flush=True)
rclpy.spin(node)
'''


def launch_setup(context, *args, **kwargs):
    """
    Called at launch time, once LaunchConfiguration values can be resolved.
    """
    # Resolve the argument values
    robot_config_file = LaunchConfiguration('robot_config_file').perform(context)
    urdf_path_arg = LaunchConfiguration('urdf_path').perform(context)
    robot_name = LaunchConfiguration('robot').perform(context)

    # With a robot descriptor and no explicit robot_config_file override, derive
    # the cuRobo YAML (and base_link) from the descriptor.
    descriptor_base_link = None
    descriptor_joint_states_topic = None
    if robot_name:
        try:
            _desc = load_descriptor(robot_name)
            descriptor_base_link = _desc['base_link']
            # Topic the robot publishes its real JointStates on, and the single
            # source of truth for it: the emulator uses /emulator/joint_states,
            # a real robot its own driver topic.
            descriptor_joint_states_topic = _desc['strategy_params'].get('joint_states_topic')
            if not robot_config_file:
                robot_config_file = _desc['curobo_config_path']
            print(f"[gen_traj.launch] robot='{robot_name}' -> config {robot_config_file}")
        except Exception as e:
            print(f"[gen_traj.launch] Warning: could not load descriptor '{robot_name}': {e}")

    if robot_config_file:
        robot_config_file = _resolve_path(robot_config_file, os.getcwd())

    # Fallback urdf_path — if the robot config carries no urdf_path and none was
    # passed, point at this well-known generated location and let the node's own
    # validation surface the error if it is missing. Robot-abstract: no specific
    # robot is assumed (the robot repo supplies its URDF/config at launch).
    default_urdf_path = '/tmp/generated_robot.urdf'

    # urdf_path defaults to the empty string: unset means "read it from
    # robot_config_file", an explicit value wins.
    if not urdf_path_arg or urdf_path_arg == '':
        urdf_path_resolved = get_urdf_path_from_config(robot_config_file, default_urdf_path)
        print(f"[gen_traj.launch] Loading urdf_path from config: {urdf_path_resolved}")
    else:
        urdf_path_resolved = urdf_path_arg
        print(f"[gen_traj.launch] Using provided urdf_path: {urdf_path_resolved}")

    # base_link: descriptor first, otherwise read from the cuRobo YAML.
    default_base_link = descriptor_base_link or "base_0"
    base_link = get_base_link_from_config(robot_config_file, default_base_link)
    print(f"[gen_traj.launch] Using base_link: {base_link}")

    # robot_state_publisher wants the URDF as a string, not a path.
    try:
        with open(urdf_path_resolved, 'r') as urdf_file:
            urdf_content = urdf_file.read()
    except FileNotFoundError:
        print(f"[gen_traj.launch] ERROR: URDF file not found: {urdf_path_resolved}")
        urdf_content = ""

    curobov2_ros_launch_dir = os.path.join(
        get_package_share_directory('curobov2_ros'), 'launch')

    from launch_ros.actions import Node as RosNode

    mapper_extent_xyz = ast.literal_eval(
        LaunchConfiguration('mapper_extent_xyz').perform(context))

    def _camera_argv(name):
        raw = (LaunchConfiguration(name).perform(context) or '').strip()
        if not raw:
            return []
        try:
            value = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            return [raw]  # a bare topic string counts as one camera
        return value if isinstance(value, list) else [value]

    camera_topics = _camera_argv('camera_topic')
    camera_info_topics = _camera_argv('camera_info_topic')

    # launch_ros cannot carry an EMPTY array as a Node parameter: an empty
    # list normalizes to `()`, which evaluate_parameter_dict then rejects
    # ('Expected value ... but got ()'). The node's own declared defaults are
    # non-empty arrays, so mirror that here when no cameras are configured
    # (an empty-string slot = an inactive camera).
    camera_topics = camera_topics or ['']
    camera_info_topics = camera_info_topics or ['']

    nodes = [
        # The state publishers are declared inline rather than pulled in from
        # another launch file, so they receive the URDF resolved above for the
        # selected robot instead of a hardcoded one.
        RosNode(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            name='robot_state_publisher',
            output='screen',
            parameters=[{
                'robot_description': urdf_content,
            }]
        ),

        RosNode(
            package='joint_state_publisher',
            executable='joint_state_publisher',
            name='joint_state_publisher',
            output='screen',
            parameters=[{
                # Feedback topic of the selected robot, read from its descriptor.
                # This used to be hardcoded to the emulator, so RViz showed a
                # robot frozen at zero as soon as a real one was launched.
                'source_list': [
                    descriptor_joint_states_topic or '/joint_states'],
            }]
        ),

        # The planner itself (node name: unified_planner)
        Node(
            package=LaunchConfiguration('curobo_executable_package'),
            executable=LaunchConfiguration('curobo_executable'),
            output='screen',
            parameters=[{
                'robot': robot_name,
                'robot_config_file': LaunchConfiguration('robot_config_file'),
                # The URDF the launch resolved (explicit arg, or the config's
                # yml-relative path). The C++ planner forwards this to the
                # runtime's robot_model_build; without it the Python bridge
                # falls back to the config's relative urdf_path, which cuRobo
                # resolves under its (possibly empty) content/assets tree.
                'urdf_path': urdf_path_resolved,
                # Native C++ runtime selection. The Python executable ignores
                # these overrides; curobo_trajectory_planner_cpp reads them in
                # its pre-node resolver (see curobo_cpp_runtime/README.md).
                'curobo_runtime': LaunchConfiguration('curobo_runtime'),
                'curobo_artifact_root': LaunchConfiguration('curobo_artifact_root'),
                'curobo_artifact_sm': LaunchConfiguration('curobo_artifact_sm'),
                'push_esdf_to_solvers': ParameterValue(
                    LaunchConfiguration('push_esdf_to_solvers'), value_type=bool),
                'max_batch_size': ParameterValue(
                    LaunchConfiguration('max_batch_size'), value_type=int),
                'warmup_ik_batch_size': ParameterValue(
                    LaunchConfiguration('warmup_ik_batch_size'), value_type=int),
                'warmup_fk_batch_size': ParameterValue(
                    LaunchConfiguration('warmup_fk_batch_size'), value_type=int),
                'camera_topic': camera_topics,
                'camera_info_topic': camera_info_topics,
                'camera_frame_rate_hz': [30.0],
                'base_link': base_link,
                'world_file': LaunchConfiguration('world_file'),
                # ESDF/voxel resolution (shared by Mapper ESDF, collision cache
                # and the published voxel grid). Forwarded from leeloo.
                # value_type is explicit on every forwarded scalar: without it
                # launch_ros infers the type from the string, so `voxel_size:=1`
                # would yield an int and fail the node's double declaration.
                'voxel_size': ParameterValue(
                    LaunchConfiguration('voxel_size'), value_type=float),
                # Planning retries per request (MotionPlanner.plan_pose).
                'max_attempts': ParameterValue(
                    LaunchConfiguration('max_attempts'), value_type=int),
                # Rewind the solver RNG before every plan (benchmark parity:
                # each request then sees the same candidate stream, as the
                # native leg's per-problem reset_seed does). Plan-time — a
                # `ros2 param set` re-takes effect on the next request, no
                # rebuild. The parity benchmark's server launches with
                # reset_seed_per_plan:=true; every other launch leaves the
                # stream advancing.
                'reset_seed_per_plan': ParameterValue(
                    LaunchConfiguration('reset_seed_per_plan'), value_type=bool),
                # Trajopt candidate trajectories per problem (the seed axis: each
                # seed is a full trajectory-optimization solve, so per-plan latency
                # scales ~linearly with it; baked into solver buffers at build
                # time). Node default 12; the parity benchmark's reference
                # envelope lowers this to the native recipe's 4 (ik=32/trajopt=4).
                'num_trajopt_seeds': ParameterValue(
                    LaunchConfiguration('num_trajopt_seeds'), value_type=int),
                # Torque-limited planning (reference 'with torque limits'
                # table): load_dynamics builds the inverse-dynamics model into
                # the robot_cfg (must be set at startup — RobotModelManager
                # builds the cfg once) and robot_payload_mass patches the
                # attached_object inertia onto the MotionPlanner (the
                # reference script's update_links_inertial). Payload only
                # applies with load_dynamics:=true.
                'load_dynamics': ParameterValue(
                    LaunchConfiguration('load_dynamics'), value_type=bool),
                'robot_payload_mass': ParameterValue(
                    LaunchConfiguration('robot_payload_mass'), value_type=float),
                # CUDA-graph capture for solver rollouts (default true; the node
                # also declares it, but forwarding keeps `:=false` usable — see
                # the parity benchmark's timing-attribution diagnostics).
                'use_cuda_graph': ParameterValue(
                    LaunchConfiguration('use_cuda_graph'), value_type=bool),
                # IK has its own graph switch: the node declares
                # ik_use_cuda_graph (default false) separately from the motion
                # solver's use_cuda_graph. Benchmark parity needs it enabled —
                # the published C++ IK numbers are CUDA-graph timings.
                'ik_use_cuda_graph': ParameterValue(
                    LaunchConfiguration('ik_use_cuda_graph'), value_type=bool),
                'num_ik_seeds': ParameterValue(
                    LaunchConfiguration('num_ik_seeds'), value_type=int),
                # Deployment default matches the node declaration. The IK
                # benchmark legs flip this at runtime for the plain/cfree A/B.
                'ik_collision_check': ParameterValue(
                    LaunchConfiguration('ik_collision_check'), value_type=bool),
                # How sphere/cylinder/capsule obstacles are converted for the
                # solver-bound scenes: 'cuboid' (fast OBB approximation,
                # default, matches native get_obb_world geometry) or 'mesh'
                # (exact trimesh, legacy — ~12x slower collision kernels).
                'obstacle_collision_mode': LaunchConfiguration(
                    'obstacle_collision_mode'),
                # Solver collision-cache capacities: curobo's Warp kernels
                # launch one thread per (sphere, padded obstacle slot) per
                # type, so a padded cache slows every solver iteration (the
                # old 100/100 default was ~7x native's exact {obb: n_cubes}).
                # Defaults cover typical worlds; exceeding the capacity raises
                # loudly on add_object, so raise these only when a deployment
                # legitimately needs more slots.
                'collision_cache_cuboid': ParameterValue(
                    LaunchConfiguration('collision_cache_cuboid'), value_type=int),
                'collision_cache_mesh': ParameterValue(
                    LaunchConfiguration('collision_cache_mesh'), value_type=int),
                # Feedback publish period (s) during open-loop execution.
                'time_dilation_factor': ParameterValue(
                    LaunchConfiguration('time_dilation_factor'), value_type=float),
                # Build-time: baked into the MotionPlanner at construction.
                'collision_activation_distance': ParameterValue(
                    LaunchConfiguration('collision_activation_distance'),
                    value_type=float),
                # Output voxel grid geometry for the U-Net consumer:
                # 128^3 @ 0.02 m centred on the robot base (extent = 128 * 0.02).
                'mapper_extent_xyz': mapper_extent_xyz,
                'mapper_grid_center': [0.0, 0.0, 0.0],
                # Mapper depth-projection resolution. The Mapper allocates its
                # GPU projection kernel ONCE for this exact (H, W), so every
                # depth frame fed to mapper.integrate() must be resized to this
                # resolution (and its intrinsics scaled accordingly) before
                # integration — see camera_depth_map_strategy.callback_depth_map.
                # Defaults to the Azure Kinect depth_to_rgb size (1280x720).
                # Controllable as ROS params: mapper_image_width / mapper_image_height.
                'mapper_image_width': 1280,
                'mapper_image_height': 720,
                # Sparse voxel topic publish rate (Hz); <= 0 disables it.
                'sparse_voxel_publish_rate': 7.0,
                # Per-plan joint-trajectory debug plot as an RGB Image on
                # /<node>/motion_plan_debug (RViz/viser display). Off by default;
                # the franka/ur10e compose demos enable it (:=true).
                'publish_plan_debug_image': ParameterValue(
                    LaunchConfiguration('publish_plan_debug_image'), value_type=bool),
            }]
        ),

        # Trajectory preview pipeline (the translucent ghost robot in RViz).
        # /<planner_node>/trajectory/joint_states is published by no node in
        # this repository: it comes from the trajectory_preview/
        # TrajectoryPreviewPanel RViz panel (rviz/rviz_curobo.rviz), which
        # replays the ghost strategy's namespaced JointTrajectory topic
        # (e.g. /curobo_trajectory_planner/trajectory) that GhostStrategy
        # publishes. It only looks orphaned -- do not "fix" it.
        RosNode(
            package='joint_state_publisher',
            executable='joint_state_publisher',
            namespace='preview',
            condition=IfCondition(LaunchConfiguration('gui')),
            parameters=[{
                'source_list': ['/curobo_trajectory_planner/trajectory/joint_states'],
            }]
        ),

        RosNode(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            namespace='preview',
            condition=IfCondition(LaunchConfiguration('gui')),
            parameters=[{
                'robot_description': urdf_content,
                'frame_prefix': 'preview/',
            }]
        ),

        RosNode(
            package='tf2_ros',
            executable='static_transform_publisher',
            namespace='preview',
            condition=IfCondition(LaunchConfiguration('gui')),
            arguments=['0', '0', '0', '0', '0', '0', 'world', 'preview/world']
        ),

# Log an informational message
    LogInfo(
        msg='All nodes and launch files are launched'
    ),
]

    # Seed the descriptor feedback topic (joint_state_publisher's source) with
    # the robot's configured default pose, so RViz shows the robot at home
    # instead of an all-zero / joint-limit-violating pose before the first
    # emulator or driver JointState arrives.
    home_names, home_pose = get_default_pose_from_config(robot_config_file)
    home_topic = descriptor_joint_states_topic or '/joint_states'
    if home_names and home_pose and home_topic:
        nodes.append(
            ExecuteProcess(
                cmd=[
                    sys.executable, '-c', _HOME_POSE_PUBLISHER_SRC,
                    robot_config_file, home_topic,
                ],
                output='screen',
            )
        )

    # Forward the RViz config only when explicitly set: an empty string would
    # override rviz_visualization.launch.py's own default and make RViz open
    # with "-d ''" instead of the package's rviz_curobo.rviz.
    rviz_args = {'base_link': base_link}
    rviz_config_arg = LaunchConfiguration('rviz_config').perform(context)
    if rviz_config_arg:
        rviz_args['rviz_config'] = rviz_config_arg

    # RViz, included only when gui:=true
    nodes.append(
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(curobov2_ros_launch_dir, 'rviz_visualization.launch.py')
            ),
            launch_arguments=rviz_args.items(),
            condition=IfCondition(LaunchConfiguration('gui'))
        )
    )

    return nodes


def generate_launch_description():
    # Empty by default, which triggers the lookup in robot_config_file.
    declare_urdf_path = DeclareLaunchArgument(
        'urdf_path',
        default_value='',
        description='Path to the robot URDF file (if empty, loaded from robot_config_file)'
    )
    # Robot selector (descriptor robots/<robot>.yaml). Drives the cuRobo YAML,
    # the base_link and the default control strategy.
    declare_robot = DeclareLaunchArgument(
        'robot',
        default_value='emulator',
        description='Robot descriptor name (robots/<robot>.yaml) or path'
    )
    # Explicit override of the cuRobo YAML (empty = derived from the descriptor)
    declare_robot_config_file = DeclareLaunchArgument(
        'robot_config_file',
        default_value='',
        description='Override of the curobo YAML (if empty, derived from the robot descriptor)'
    )
    declare_camera_topic = DeclareLaunchArgument(
        'camera_topic',
        default_value="['']",
        description='Raw depth streams (sensor_msgs/Image), one array entry per camera, '
                    'as a Python repr e.g. [\'/depth/image\']; empty = no cameras'
    )
    declare_camera_info_topic = DeclareLaunchArgument(
        'camera_info_topic',
        default_value="['']",
        description='CameraInfo topics carrying the camera intrinsics (sensor_msgs/CameraInfo), '
                    'one array entry per camera'
    )

    declare_gui = DeclareLaunchArgument(
        'gui',
        default_value='true',
        description="Launch the RViz GUI (true/false)"
    )

    # RViz config passed through to rviz_visualization.launch.py. Empty =>
    # rviz_visualization.launch.py's own default (rviz/rviz_curobo.rviz).
    declare_rviz_config = DeclareLaunchArgument(
        'rviz_config',
        default_value='',
        description='RViz config file (absolute path) used when gui:=true; '
                    'empty = package default rviz/rviz_curobo.rviz'
    )

    declare_world_file = DeclareLaunchArgument(
        'world_file',
        default_value='',
        description='Path to the world configuration file (world config YAML)'
    )

    # Runtime backend selector. `python` preserves the historical launch
    # behaviour; `cpp` selects curobo_trajectory_planner_cpp and requires a
    # matching exported artifact under curobo_artifact_root. `auto` lets the
    # C++ resolver pick native when the artifact is valid.
    declare_curobo_executable_package = DeclareLaunchArgument(
        'curobo_executable_package',
        default_value='curobov2_ros',
        description='Package that installs the planner executable. The native '
                    'C++ executable lives in curobo_cpp_runtime.'
    )
    declare_curobo_executable = DeclareLaunchArgument(
        'curobo_executable',
        default_value='curobo_trajectory_planner',
        description='Planner executable: curobo_trajectory_planner (Python) or '
                    'curobo_trajectory_planner_cpp (native C++ runtime)'
    )
    declare_curobo_runtime = DeclareLaunchArgument(
        'curobo_runtime',
        default_value='python',
        description='Runtime backend for the C++ executable: python, cpp or auto'
    )
    declare_curobo_artifact_root = DeclareLaunchArgument(
        'curobo_artifact_root',
        default_value='/opt/curobo/artifacts',
        description='Root of the exported native artifact bundles (robot/sm_XX)'
    )
    declare_curobo_artifact_sm = DeclareLaunchArgument(
        'curobo_artifact_sm',
        default_value='',
        description='Artifact architecture directory, e.g. sm_89; empty = auto-detect'
    )
    declare_push_esdf_to_solvers = DeclareLaunchArgument(
        'push_esdf_to_solvers',
        default_value='true',
        description='Forward the mapper ESDF into solver collision checks. Disable '
                    'for the native benchmark, whose exported artifacts cover '
                    'static cuboid worlds only.'
    )
    declare_max_batch_size = DeclareLaunchArgument(
        'max_batch_size', default_value='1',
        description='Maximum IK/FK batch size allocated by the solvers'
    )
    declare_warmup_ik_batch_size = DeclareLaunchArgument(
        'warmup_ik_batch_size', default_value='1',
        description='Batch size of the startup IK warmup (and the /ik_batch envelope)'
    )
    declare_warmup_fk_batch_size = DeclareLaunchArgument(
        'warmup_fk_batch_size', default_value='1',
        description='Batch size of the startup FK warmup (and the /fk_batch envelope)'
    )

    return LaunchDescription([
        declare_robot,
        declare_urdf_path,
        declare_robot_config_file,
        declare_camera_topic,
        declare_camera_info_topic,
        declare_gui,
        declare_rviz_config,
        declare_world_file,
        declare_curobo_executable_package,
        declare_curobo_executable,
        declare_curobo_runtime,
        declare_curobo_artifact_root,
        declare_curobo_artifact_sm,
        declare_push_esdf_to_solvers,
        declare_max_batch_size,
        declare_warmup_ik_batch_size,
        declare_warmup_fk_batch_size,
        # The defaults below MUST stay aligned with the declare_parameter() calls
        # in unified_planner_node.py: they are forwarded to the node and therefore
        # override its own defaults.
        DeclareLaunchArgument(
            'max_attempts', default_value='1',
            description='Planning retries per request (MotionPlanner.plan_pose)'
        ),
        DeclareLaunchArgument(
            'reset_seed_per_plan', default_value='false',
            description='Rewind the solver RNG before every plan, so each '
                        'request sees the same candidate stream (the '
                        'reference benchmark\'s per-problem reset_seed — '
                        'benchmark parity only; a live server otherwise draws '
                        'fresh seeds per request)'
        ),
        DeclareLaunchArgument(
            'num_trajopt_seeds', default_value='12',
            description='Trajopt candidate trajectories per problem (seed axis); '
                        'the parity benchmark reference envelope sets this to 4 '
                        'to match the native recipe'
        ),
        DeclareLaunchArgument(
            'load_dynamics', default_value='false',
            description='Build the inverse-dynamics model into the robot_cfg '
                        '(torque-limited planning — the reference page\'s '
                        '"with torque limits" table). Startup-only: the robot_cfg '
                        'is built once in RobotModelManager.'
        ),
        DeclareLaunchArgument(
            'robot_payload_mass', default_value='0.0',
            description='Attached-object payload mass in kg patched onto the '
                        'MotionPlanner (reference default 3.0 = full payload). '
                        'Only applies with load_dynamics:=true.'
        ),
        DeclareLaunchArgument(
            'time_dilation_factor', default_value='1.0',
            description='Trajectory re-timing: multiplies the stamped per-point dt '
                        'as 1/factor. 1.0 = nominal; <1.0 slows the motion, >1.0 speeds it up. '
                        'Also gates execute() feedback re-read cadence'
        ),
        DeclareLaunchArgument(
            'voxel_size', default_value='0.05',
            description='Voxel size (m) shared by the perception ESDF, the collision cache '
                        'and the published voxel grid. Smaller = finer, cubic VRAM cost'
        ),
        DeclareLaunchArgument(
            'mapper_extent_xyz', default_value='[2.56, 2.56, 2.56]',
            description="Extent (m) of the Mapper voxel grid, as a Python repr of a list [x, y, z]"
        ),
        DeclareLaunchArgument(
            'collision_activation_distance', default_value='0.025',
            description='Distance (m) at which the collision cost activates. Build-time: '
                        'baked into the MotionPlanner, changing it at runtime needs a rebuild'
        ),
        DeclareLaunchArgument(
            'publish_plan_debug_image', default_value='false',
            description='Publish the per-plan joint-trajectory debug plot as an RGB image '
                        'on /<node>/motion_plan_debug (RViz/viser demo display; off by default)'
        ),
        DeclareLaunchArgument(
            'use_cuda_graph', default_value='true',
            description='Enable CUDA-graph capture for the solver rollouts. Diagnostic: '
                        'set :=false to isolate mid-plan graph re-capture cost (the parity '
                        'benchmark README \'timing attribution\' section)'
        ),
        DeclareLaunchArgument(
            'ik_use_cuda_graph', default_value='false',
            description='Enable CUDA-graph capture for the standalone IK solver. The '
                        'node default is false (each new batch width recaptures); the '
                        'published C++ IK benchmark runs with graphs enabled.'
        ),
        DeclareLaunchArgument(
            'num_ik_seeds', default_value='32',
            description='Number of IK seeds for the standalone IK solver '
                        '(node default 32).'
        ),
        DeclareLaunchArgument(
            'ik_collision_check', default_value='true',
            description='Standalone IK collision mode (node default true). Benchmarks '
                        'flip this at runtime for the plain/cfree comparison.'
        ),
        DeclareLaunchArgument(
            'obstacle_collision_mode', default_value='cuboid',
            description='Conversion of sphere/cylinder/capsule obstacles for solver-bound '
                        'scenes: cuboid (fast OBB approximation, default) or mesh (exact '
                        'trimesh geometry, legacy behaviour — ~12x slower per-attempt '
                        'collision kernels)'
        ),
        DeclareLaunchArgument(
            'collision_cache_cuboid', default_value='32',
            description='Solver collision-cache capacity (cuboid slots). curobo\'s Warp '
                        'kernels launch one thread per (sphere, obstacle slot), so padding '
                        'slows every solver iteration; exceeding the capacity raises loudly '
                        'on add_object. Raise only when a deployment needs more cuboids.'
        ),
        DeclareLaunchArgument(
            'collision_cache_mesh', default_value='4',
            description='Solver collision-cache capacity (mesh slots). Same trade-off as '
                        'collision_cache_cuboid; 4 covers typical user meshes. Set 0 to '
                        'disable the mesh collision kernel entirely (no meshes in the world).'
        ),

        # OpaqueFunction defers the body until LaunchConfigurations can be resolved
        OpaqueFunction(function=launch_setup)
    ])
